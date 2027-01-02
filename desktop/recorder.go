package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	StateIdle       = "idle"
	StateRecording  = "recording"
	StateFinalizing = "finalizing"
	pcmFrameBytes   = 3200 // 100 ms of 16 kHz mono s16le
)

type StatusSnapshot struct {
	State          string  `json:"state"`
	Title          string  `json:"title"`
	Lang           string  `json:"lang"`
	RequestedLang  string  `json:"requested_lang"`
	AudioMode      string  `json:"audio_mode"`
	ElapsedSec     float64 `json:"elapsed_sec"`
	KeepAudio      bool    `json:"keep_audio"`
	ADBSerial      string  `json:"adb_serial"`
	WorkerRSSKB    uint64  `json:"worker_rss_kb"`
	Transcript     string  `json:"transcript"`
	Partial        string  `json:"partial"`
	LastNoteFile   string  `json:"last_note_file"`
	LastAudioFile  string  `json:"last_audio_file"`
	LastError      string  `json:"last_error"`
	CommittedCount int     `json:"committed_count"`
}

type StartRequest struct {
	Title     string `json:"title"`
	Lang      string `json:"lang"`
	AudioMode string `json:"audio_mode"`
}

type NoteInfo struct {
	Name       string `json:"name"`
	Title      string `json:"title"`
	AudioFile  string `json:"audio_file"`
	ModTime    string `json:"mod_time"`
	SizeBytes  int64  `json:"size_bytes"`
	HasSummary bool   `json:"has_summary"`
}

type activeSession struct {
	title         string
	requestedLang string
	activeLang    string
	audioMode     string
	keepAudio     bool
	startedAt     time.Time
	noteBase      string
	notePath      string
	audioPath     string
	audioFile     string
	sinkMonitor   string
	micSource     string

	ffmpegCmd   *exec.Cmd
	ffmpegStdin io.WriteCloser
	ffmpegDone  chan error
	workerConn  net.Conn
	workerDone  chan struct{}
	stopOnce    sync.Once
}

type Recorder struct {
	mu      sync.Mutex
	cfgPath string
	cfg     Config

	state         string
	active        *activeSession
	committed     []Word
	openWords     []Word
	tailWords     []Word
	workerRSSKB   uint64
	adbSerial     string
	lastNoteFile  string
	lastAudioFile string
	lastError     string

	subsMu sync.Mutex
	subs   map[chan string]struct{}
}

func NewRecorder(cfgPath string, cfg Config) *Recorder {
	return &Recorder{
		cfgPath: cfgPath,
		cfg:     cfg,
		state:   StateIdle,
		subs:    make(map[chan string]struct{}),
	}
}

func (r *Recorder) GetConfig() Config {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.cfg
}

func (r *Recorder) UpdateConfig(cfg Config) error {
	normalizeConfig(&cfg)
	if err := SaveConfig(r.cfgPath, cfg); err != nil {
		return err
	}
	applyEnvOverrides(&cfg)
	r.mu.Lock()
	r.cfg = cfg
	r.mu.Unlock()
	r.broadcastStatus()
	return nil
}

func (r *Recorder) Subscribe() chan string {
	ch := make(chan string, 32)
	r.subsMu.Lock()
	r.subs[ch] = struct{}{}
	r.subsMu.Unlock()
	return ch
}

func (r *Recorder) Unsubscribe(ch chan string) {
	r.subsMu.Lock()
	if _, ok := r.subs[ch]; ok {
		delete(r.subs, ch)
		close(ch)
	}
	r.subsMu.Unlock()
}

func (r *Recorder) broadcastStatus() {
	snap := r.Status()
	b, err := json.Marshal(snap)
	if err != nil {
		return
	}
	msg := string(b)
	r.subsMu.Lock()
	for ch := range r.subs {
		select {
		case ch <- msg:
		default:
		}
	}
	r.subsMu.Unlock()
}

func formatWords(words []Word) string {
	var b strings.Builder
	for i, w := range words {
		if w.Text == "\n" || w.Text == "\n\n" {
			b.WriteString(w.Text)
			continue
		}
		if b.Len() > 0 && i > 0 && !w.Join {
			prev := words[i-1].Text
			if prev != "\n" && prev != "\n\n" {
				b.WriteByte(' ')
			}
		} else if b.Len() > 0 && i == 0 && !w.Join {
			b.WriteByte(' ')
		}
		b.WriteString(w.Text)
	}
	return b.String()
}

func (r *Recorder) Status() StatusSnapshot {
	r.mu.Lock()
	defer r.mu.Unlock()
	snap := StatusSnapshot{
		State:          r.state,
		AudioMode:      r.cfg.AudioMode,
		RequestedLang:  r.cfg.DefaultLang,
		KeepAudio:      r.cfg.KeepAudio,
		ADBSerial:      r.adbSerial,
		WorkerRSSKB:    r.workerRSSKB,
		Transcript:     formatWords(r.committed),
		Partial:        strings.TrimSpace(formatWords(append(append([]Word(nil), r.openWords...), r.tailWords...))),
		LastNoteFile:   r.lastNoteFile,
		LastAudioFile:  r.lastAudioFile,
		LastError:      r.lastError,
		CommittedCount: len(r.committed),
	}
	if r.active != nil {
		snap.Title = r.active.title
		snap.Lang = r.active.activeLang
		snap.RequestedLang = r.active.requestedLang
		snap.AudioMode = r.active.audioMode
		snap.KeepAudio = r.active.keepAudio
		snap.ElapsedSec = time.Since(r.active.startedAt).Seconds()
	}
	return snap
}

var nonSlug = regexp.MustCompile(`[^a-zA-Z0-9]+`)

func slugify(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "meeting"
	}
	s = strings.ToLower(nonSlug.ReplaceAllString(s, "-"))
	s = strings.Trim(s, "-")
	if len(s) > 48 {
		s = strings.Trim(s[:48], "-")
	}
	if s == "" {
		return "meeting"
	}
	return s
}

func queryPulseDevice(ctx context.Context, cmdName string) (string, error) {
	out, err := exec.CommandContext(ctx, "pactl", cmdName).Output()
	if err != nil {
		return "", fmt.Errorf("pactl %s: %w", cmdName, err)
	}
	val := strings.TrimSpace(string(out))
	if val == "" {
		return "", fmt.Errorf("pactl %s returned empty", cmdName)
	}
	return val, nil
}

func buildFFmpegArgs(audioMode, sinkMonitor, micSource, opusPath string) []string {
	args := []string{"-hide_banner", "-loglevel", "error", "-nostats"}
	switch audioMode {
	case "desktop_only":
		args = append(args, "-f", "pulse", "-thread_queue_size", "512", "-i", sinkMonitor)
		if opusPath != "" {
			args = append(args, "-filter_complex", "[0:a]aresample=16000,pan=mono|c0=c0,asplit=2[pcm][rec]",
				"-map", "[pcm]", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
				"-map", "[rec]", "-c:a", "libopus", "-b:a", "24k", "-vbr", "on", "-application", "voip", "-y", opusPath)
		} else {
			args = append(args, "-af", "aresample=16000,pan=mono|c0=c0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1")
		}
	case "mic_only":
		args = append(args, "-f", "pulse", "-thread_queue_size", "512", "-i", micSource)
		if opusPath != "" {
			args = append(args, "-filter_complex", "[0:a]aresample=16000,pan=mono|c0=c0,asplit=2[pcm][rec]",
				"-map", "[pcm]", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
				"-map", "[rec]", "-c:a", "libopus", "-b:a", "24k", "-vbr", "on", "-application", "voip", "-y", opusPath)
		} else {
			args = append(args, "-af", "aresample=16000,pan=mono|c0=c0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1")
		}
	default: // desktop_and_mic
		args = append(args,
			"-f", "pulse", "-thread_queue_size", "512", "-i", sinkMonitor,
			"-f", "pulse", "-thread_queue_size", "512", "-i", micSource,
		)
		if opusPath != "" {
			args = append(args,
				"-filter_complex", "[0:a][1:a]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,aresample=16000,pan=mono|c0=c0,asplit=2[pcm][rec]",
				"-map", "[pcm]", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
				"-map", "[rec]", "-c:a", "libopus", "-b:a", "24k", "-vbr", "on", "-application", "voip", "-y", opusPath,
			)
		} else {
			args = append(args,
				"-filter_complex", "[0:a][1:a]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,aresample=16000,pan=mono|c0=c0[pcm]",
				"-map", "[pcm]", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
			)
		}
	}
	return args
}

func (r *Recorder) Start(ctx context.Context, req StartRequest) (StatusSnapshot, error) {
	r.mu.Lock()
	if r.state != StateIdle {
		cur := r.state
		r.mu.Unlock()
		return r.Status(), fmt.Errorf("cannot start: recorder is %s", cur)
	}
	cfg := r.cfg
	r.lastError = ""
	r.state = StateRecording
	r.committed = nil
	r.openWords = nil
	r.tailWords = nil
	r.mu.Unlock()

	fail := func(err error) (StatusSnapshot, error) {
		r.mu.Lock()
		r.state = StateIdle
		r.active = nil
		r.lastError = err.Error()
		r.mu.Unlock()
		r.broadcastStatus()
		return r.Status(), err
	}

	title := strings.TrimSpace(req.Title)
	if title == "" {
		title = "Meeting " + time.Now().Format("2006-01-02 15:04")
	}
	lang := strings.ToLower(strings.TrimSpace(req.Lang))
	switch lang {
	case "auto", "en", "id":
	default:
		lang = cfg.DefaultLang
	}
	mode := strings.TrimSpace(req.AudioMode)
	switch mode {
	case "desktop_and_mic", "desktop_only", "mic_only":
	default:
		mode = cfg.AudioMode
	}

	if err := os.MkdirAll(cfg.NotesDir, 0o755); err != nil {
		return fail(fmt.Errorf("create notes_dir: %w", err))
	}

	// Ensure Mi A2 worker is reachable over USB.
	pong, serial, err := EnsureWorker(ctx, cfg)
	if err != nil {
		return fail(err)
	}
	r.mu.Lock()
	r.adbSerial = serial
	r.workerRSSKB = pong.RSSKB
	r.mu.Unlock()

	// Resolve PulseAudio / PipeWire devices at start time so headset switches work automatically.
	var sinkMonitor, micSource string
	if mode == "desktop_and_mic" || mode == "desktop_only" {
		sink, err := queryPulseDevice(ctx, "get-default-sink")
		if err != nil {
			return fail(err)
		}
		sinkMonitor = sink + ".monitor"
	}
	if mode == "desktop_and_mic" || mode == "mic_only" {
		src, err := queryPulseDevice(ctx, "get-default-source")
		if err != nil {
			return fail(err)
		}
		micSource = src
	}

	now := time.Now()
	baseName := fmt.Sprintf("%s_%s", now.Format("2006-01-02_15-04-05"), slugify(title))
	notePath := filepath.Join(cfg.NotesDir, baseName+".md")
	audioFile := ""
	audioPath := ""
	if cfg.KeepAudio {
		audioFile = baseName + ".opus"
		audioPath = filepath.Join(cfg.NotesDir, audioFile)
	}

	// Connect dedicated TCP stream to Mi A2 worker.
	dialer := net.Dialer{Timeout: 5 * time.Second}
	conn, err := dialer.DialContext(ctx, "tcp", cfg.WorkerAddr)
	if err != nil {
		return fail(fmt.Errorf("connect worker: %w", err))
	}
	startPayload := fmt.Sprintf("lang=%s\nbeam=%d\n", lang, cfg.Beam)
	if err := WriteFrame(conn, CmdStart, []byte(startPayload)); err != nil {
		_ = conn.Close()
		return fail(fmt.Errorf("send START: %w", err))
	}

	br := bufio.NewReader(conn)
	readyLine, err := br.ReadBytes('\n')
	if err != nil {
		_ = conn.Close()
		return fail(fmt.Errorf("read worker ready: %w", err))
	}
	var readyEv WorkerEvent
	if err := json.Unmarshal(readyLine, &readyEv); err != nil {
		_ = conn.Close()
		return fail(fmt.Errorf("parse worker ready: %w", err))
	}
	if readyEv.Type == "error" {
		_ = conn.Close()
		return fail(fmt.Errorf("worker error: %s", readyEv.Message))
	}

	// Spawn ffmpeg ONLY now that the user explicitly triggered recording.
	ffArgs := buildFFmpegArgs(mode, sinkMonitor, micSource, audioPath)
	ffCmd := exec.Command("ffmpeg", ffArgs...)
	ffStdin, err := ffCmd.StdinPipe()
	if err != nil {
		_ = conn.Close()
		return fail(fmt.Errorf("ffmpeg stdin: %w", err))
	}
	ffStdout, err := ffCmd.StdoutPipe()
	if err != nil {
		_ = conn.Close()
		return fail(fmt.Errorf("ffmpeg stdout: %w", err))
	}
	var ffStderr strings.Builder
	ffCmd.Stderr = &ffStderr
	if err := ffCmd.Start(); err != nil {
		_ = conn.Close()
		return fail(fmt.Errorf("start ffmpeg: %w", err))
	}

	sess := &activeSession{
		title:         title,
		requestedLang: lang,
		activeLang:    readyEv.Lang,
		audioMode:     mode,
		keepAudio:     cfg.KeepAudio,
		startedAt:     now,
		noteBase:      baseName,
		notePath:      notePath,
		audioPath:     audioPath,
		audioFile:     audioFile,
		sinkMonitor:   sinkMonitor,
		micSource:     micSource,
		ffmpegCmd:     ffCmd,
		ffmpegStdin:   ffStdin,
		ffmpegDone:    make(chan error, 1),
		workerConn:    conn,
		workerDone:    make(chan struct{}),
	}

	r.mu.Lock()
	r.active = sess
	if readyEv.RSSKB > 0 {
		r.workerRSSKB = readyEv.RSSKB
	}
	r.mu.Unlock()

	// Reader goroutine: consumes NDJSON events from Mi A2 worker.
	go func() {
		defer close(sess.workerDone)
		for {
			line, err := br.ReadBytes('\n')
			if err != nil {
				if !errors.Is(err, io.EOF) {
					r.mu.Lock()
					if r.state == StateRecording {
						r.lastError = "worker stream: " + err.Error()
					}
					r.mu.Unlock()
				}
				return
			}
			var ev WorkerEvent
			if err := json.Unmarshal(line, &ev); err != nil {
				continue
			}
			r.handleWorkerEvent(sess, ev)
		}
	}()

	// Pump goroutine: streams 100 ms s16le frames from ffmpeg stdout to Mi A2 worker.
	go func() {
		buf := make([]byte, pcmFrameBytes)
		for {
			n, err := io.ReadFull(ffStdout, buf)
			if n > 0 {
				if werr := WriteFrame(conn, CmdAudio, buf[:n]); werr != nil {
					r.mu.Lock()
					if r.state == StateRecording {
						r.lastError = "send audio: " + werr.Error()
					}
					r.mu.Unlock()
					break
				}
			}
			if err != nil {
				break
			}
		}
		err := ffCmd.Wait()
		if err != nil && ffStderr.Len() > 0 {
			r.mu.Lock()
			if r.state == StateRecording {
				r.lastError = "ffmpeg: " + strings.TrimSpace(ffStderr.String())
			}
			r.mu.Unlock()
		}
		sess.ffmpegDone <- err
		close(sess.ffmpegDone)
	}()

	r.broadcastStatus()
	return r.Status(), nil
}

func (r *Recorder) handleWorkerEvent(sess *activeSession, ev WorkerEvent) {
	r.mu.Lock()
	if ev.RSSKB > 0 {
		r.workerRSSKB = ev.RSSKB
	}
	switch ev.Type {
	case "reset":
		sess.activeLang = ev.Lang
		r.committed = nil
		r.openWords = nil
		r.tailWords = nil
	case "commit":
		r.committed = append(r.committed, ev.Words...)
		r.openWords = nil
		r.tailWords = nil
	case "replace":
		r.committed = append([]Word(nil), ev.Words...)
		r.openWords = nil
		r.tailWords = nil
	case "partial":
		r.openWords = append([]Word(nil), ev.Open...)
		r.tailWords = append([]Word(nil), ev.Tail...)
	case "done":
		if ev.Lang != "" {
			sess.activeLang = ev.Lang
		}
	case "error":
		r.lastError = ev.Message
	}
	r.mu.Unlock()
	r.broadcastStatus()
}

func (r *Recorder) Stop(ctx context.Context) (StatusSnapshot, error) {
	r.mu.Lock()
	if r.state != StateRecording || r.active == nil {
		cur := r.state
		r.mu.Unlock()
		return r.Status(), fmt.Errorf("cannot stop: recorder is %s", cur)
	}
	sess := r.active
	cfg := r.cfg
	r.state = StateFinalizing
	r.mu.Unlock()
	r.broadcastStatus()

	// Gracefully stop ffmpeg so the .opus trailer is flushed cleanly.
	sess.stopOnce.Do(func() {
		_, _ = io.WriteString(sess.ffmpegStdin, "q\n")
		_ = sess.ffmpegStdin.Close()
	})
	select {
	case <-sess.ffmpegDone:
	case <-time.After(3 * time.Second):
		_ = sess.ffmpegCmd.Process.Signal(syscall.SIGINT)
		select {
		case <-sess.ffmpegDone:
		case <-time.After(2 * time.Second):
			_ = sess.ffmpegCmd.Process.Kill()
			<-sess.ffmpegDone
		}
	}

	// Tell Mi A2 worker to finish and run tinypar formatting.
	_ = WriteFrame(sess.workerConn, CmdStop, nil)
	select {
	case <-sess.workerDone:
	case <-time.After(20 * time.Second):
	}
	_ = sess.workerConn.Close()

	durationSec := time.Since(sess.startedAt).Seconds()
	r.mu.Lock()
	words := append([]Word(nil), r.committed...)
	if len(words) == 0 && (len(r.openWords) > 0 || len(r.tailWords) > 0) {
		words = append(append([]Word(nil), r.openWords...), r.tailWords...)
	}
	lang := sess.activeLang
	r.mu.Unlock()

	noteContent := renderNoteMarkdown(sess.title, sess.startedAt, lang, durationSec, sess.audioMode, sess.audioFile, words)
	if err := os.WriteFile(sess.notePath, []byte(noteContent), 0o600); err != nil {
		r.mu.Lock()
		r.lastError = "write note: " + err.Error()
		r.state = StateIdle
		r.active = nil
		r.mu.Unlock()
		r.broadcastStatus()
		return r.Status(), err
	}

	r.mu.Lock()
	r.lastNoteFile = filepath.Base(sess.notePath)
	r.lastAudioFile = sess.audioFile
	r.state = StateIdle
	r.active = nil
	r.openWords = nil
	r.tailWords = nil
	r.mu.Unlock()
	r.broadcastStatus()

	sendNotification("tinyasr-note", fmt.Sprintf("Saved %s (%.0fs, %s)", filepath.Base(sess.notePath), durationSec, lang))

	// Optional automatic LLM summarization in background so Stop returns immediately.
	if cfg.LLM.AutoSummarize && strings.TrimSpace(cfg.LLM.BaseURL) != "" && strings.TrimSpace(cfg.LLM.Model) != "" && len(words) > 0 {
		notePath := sess.notePath
		llmCfg := cfg.LLM
		go func() {
			bgCtx, cancel := context.WithTimeout(context.Background(), 100*time.Second)
			defer cancel()
			if _, err := SummarizeNoteFile(bgCtx, llmCfg, notePath); err != nil {
				r.mu.Lock()
				r.lastError = "auto-summarize: " + err.Error()
				r.mu.Unlock()
				r.broadcastStatus()
				sendNotification("tinyasr-note", "Auto-summary failed: "+err.Error())
				return
			}
			sendNotification("tinyasr-note", "Summary added to "+filepath.Base(notePath))
		}()
	}

	return r.Status(), nil
}

func (r *Recorder) Toggle(ctx context.Context, req StartRequest) (StatusSnapshot, error) {
	r.mu.Lock()
	st := r.state
	r.mu.Unlock()
	if st == StateIdle {
		return r.Start(ctx, req)
	}
	if st == StateRecording {
		return r.Stop(ctx)
	}
	return r.Status(), fmt.Errorf("recorder is busy (%s)", st)
}

func formatTimestamp(sec float64) string {
	if sec < 0 {
		sec = 0
	}
	total := int(sec)
	h := total / 3600
	m := (total % 3600) / 60
	s := total % 60
	if h > 0 {
		return fmt.Sprintf("%02d:%02d:%02d", h, m, s)
	}
	return fmt.Sprintf("%02d:%02d", m, s)
}

func renderParagraphsWithTimestamps(words []Word) string {
	if len(words) == 0 {
		return "_No speech detected._\n"
	}
	var out strings.Builder
	var cur []Word
	flush := func() {
		if len(cur) == 0 {
			return
		}
		text := strings.TrimSpace(formatWords(cur))
		if text != "" {
			fmt.Fprintf(&out, "**[%s]** %s\n\n", formatTimestamp(cur[0].Start), text)
		}
		cur = cur[:0]
	}
	for _, w := range words {
		if w.Text == "\n\n" || w.Text == "\n" {
			flush()
			continue
		}
		cur = append(cur, w)
	}
	flush()
	if out.Len() == 0 {
		return "_No speech detected._\n"
	}
	return out.String()
}

func renderNoteMarkdown(title string, startedAt time.Time, lang string, durationSec float64, audioMode, audioFile string, words []Word) string {
	var b strings.Builder
	b.WriteString("---\n")
	fmt.Fprintf(&b, "title: %q\n", title)
	fmt.Fprintf(&b, "date: %s\n", startedAt.Format(time.RFC3339))
	fmt.Fprintf(&b, "language: %s\n", lang)
	fmt.Fprintf(&b, "duration: %s\n", formatTimestamp(durationSec))
	fmt.Fprintf(&b, "audio_mode: %s\n", audioMode)
	if audioFile != "" {
		fmt.Fprintf(&b, "audio_file: %q\n", audioFile)
	}
	b.WriteString("---\n\n")
	fmt.Fprintf(&b, "# %s\n\n", title)
	if audioFile != "" {
		fmt.Fprintf(&b, "Audio: [%s](%s)\n\n", audioFile, audioFile)
	}
	b.WriteString("## Transcript\n\n")
	b.WriteString(renderParagraphsWithTimestamps(words))
	return b.String()
}

func ListNotes(notesDir string) ([]NoteInfo, error) {
	entries, err := os.ReadDir(notesDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []NoteInfo{}, nil
		}
		return nil, err
	}
	var notes []NoteInfo
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".md") {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		full := filepath.Join(notesDir, e.Name())
		head, _ := os.ReadFile(full)
		text := string(head)
		title := strings.TrimSuffix(e.Name(), ".md")
		audioFile := ""
		for _, line := range strings.Split(text, "\n") {
			if strings.HasPrefix(line, "title: ") {
				title = strings.Trim(strings.TrimPrefix(line, "title: "), `"`)
			} else if strings.HasPrefix(line, "audio_file: ") {
				audioFile = strings.Trim(strings.TrimPrefix(line, "audio_file: "), `"`)
			} else if line == "## Transcript" {
				break
			}
		}
		notes = append(notes, NoteInfo{
			Name:       e.Name(),
			Title:      title,
			AudioFile:  audioFile,
			ModTime:    info.ModTime().Format(time.RFC3339),
			SizeBytes:  info.Size(),
			HasSummary: strings.Contains(text, "## Summary\n"),
		})
	}
	sort.Slice(notes, func(i, j int) bool {
		return notes[i].ModTime > notes[j].ModTime
	})
	return notes, nil
}

func sendNotification(title, body string) {
	if _, err := exec.LookPath("notify-send"); err != nil {
		return
	}
	_ = exec.Command("notify-send", "-r", "87651", "-a", "tinyasr-note", title, body).Run()
}
