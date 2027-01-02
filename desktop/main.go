package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func apiBaseURL(cfg Config) string {
	addr := cfg.ListenAddr
	if strings.HasPrefix(addr, ":") {
		addr = "127.0.0.1" + addr
	}
	return "http://" + addr
}

func callControlAPI(cfg Config, method, path string, body any) (StatusSnapshot, error) {
	var snap StatusSnapshot
	var r io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return snap, err
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, apiBaseURL(cfg)+path, r)
	if err != nil {
		return snap, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return snap, err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(io.LimitReader(resp.Body, 1024*1024))
	if resp.StatusCode >= 300 {
		var errResp struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(data, &errResp) == nil && errResp.Error != "" {
			return snap, fmt.Errorf("%s", errResp.Error)
		}
		return snap, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
	}
	_ = json.Unmarshal(data, &snap)
	return snap, nil
}

func detectRepoRoot() string {
	cwd, err := os.Getwd()
	if err != nil {
		return "."
	}
	if _, err := os.Stat(filepath.Join(cwd, "models", "en-ru-uk.tzf.gz")); err == nil {
		return cwd
	}
	parent := filepath.Dir(cwd)
	if _, err := os.Stat(filepath.Join(parent, "models", "en-ru-uk.tzf.gz")); err == nil {
		return parent
	}
	return cwd
}

func watchEvents(cfg Config) error {
	url := apiBaseURL(cfg) + "/api/events"
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", "text/event-stream")
	resp, err := (&http.Client{}).Do(req)
	if err != nil {
		return fmt.Errorf("connect %s: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("unexpected HTTP %d", resp.StatusCode)
	}
	fmt.Printf("Watching %s (Ctrl+C to exit)\n", url)
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lastTx := ""
	lastState := ""
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		raw := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		var snap StatusSnapshot
		if err := json.Unmarshal([]byte(raw), &snap); err != nil {
			continue
		}
		if snap.State != lastState {
			lastState = snap.State
			lastTx = ""
			rss := ""
			if snap.WorkerRSSKB > 0 {
				rss = fmt.Sprintf(" | Mi A2 %.1f MB", float64(snap.WorkerRSSKB)/1024.0)
			}
			switch snap.State {
			case StateRecording:
				fmt.Printf("\n[● REC %s | %s | %s%s]\n", formatTimestamp(snap.ElapsedSec), snap.Lang, snap.AudioMode, rss)
			case StateFinalizing:
				fmt.Printf("\n[SAVING…%s]\n", rss)
			default:
				if snap.LastNoteFile != "" {
					fmt.Printf("\n[IDLE | last=%s%s]\n", snap.LastNoteFile, rss)
				} else {
					fmt.Printf("\n[IDLE%s]\n", rss)
				}
			}
		}
		if len(snap.Transcript) > len(lastTx) && strings.HasPrefix(snap.Transcript, lastTx) {
			delta := snap.Transcript[len(lastTx):]
			fmt.Print(delta)
			lastTx = snap.Transcript
		} else if snap.Transcript != lastTx && snap.Transcript != "" {
			fmt.Printf("\n%s", snap.Transcript)
			lastTx = snap.Transcript
		}
	}
	return sc.Err()
}

func usage() {
	fmt.Fprintf(os.Stderr, `tinyasr-note — Low-memory Ubuntu + Mi A2 meeting note-taker

Usage:
  tinyasr-note serve [--config PATH] [--notes-dir PATH] [--listen ADDR]
  tinyasr-note toggle [--title TEXT] [--lang auto|en|id] [--audio desktop_and_mic|desktop_only|mic_only]
  tinyasr-note start [--title TEXT] [--lang auto|en|id] [--audio desktop_and_mic|desktop_only|mic_only]
  tinyasr-note stop
  tinyasr-note status
  tinyasr-note watch
  tinyasr-note summarize <note.md> [--config PATH]
  tinyasr-note deploy-phone [--repo-root PATH] [--config PATH]
  tinyasr-note config-init [--config PATH]
`)
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	sub := os.Args[1]
	fs := flag.NewFlagSet(sub, flag.ExitOnError)
	cfgPath := fs.String("config", defaultConfigPath(), "config file path")

	switch sub {
	case "serve":
		notesDir := fs.String("notes-dir", "", "override notes directory")
		listen := fs.String("listen", "", "override listen address")
		_ = fs.Parse(os.Args[2:])
		cfg, err := LoadConfig(*cfgPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "load config: %v\n", err)
			os.Exit(1)
		}
		if *notesDir != "" {
			cfg.NotesDir = expandHome(*notesDir)
		}
		if *listen != "" {
			cfg.ListenAddr = *listen
		}
		if err := Serve(*cfgPath, cfg); err != nil {
			fmt.Fprintf(os.Stderr, "server error: %v\n", err)
			os.Exit(1)
		}

	case "toggle", "start":
		title := fs.String("title", "", "meeting title")
		lang := fs.String("lang", "", "auto, en, or id")
		audio := fs.String("audio", "", "desktop_and_mic, desktop_only, or mic_only")
		_ = fs.Parse(os.Args[2:])
		cfg, err := LoadConfig(*cfgPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "load config: %v\n", err)
			os.Exit(1)
		}
		path := "/api/record/toggle"
		if sub == "start" {
			path = "/api/record/start"
		}
		snap, err := callControlAPI(cfg, http.MethodPost, path, StartRequest{
			Title:     *title,
			Lang:      *lang,
			AudioMode: *audio,
		})
		if err != nil {
			sendNotification("tinyasr-note", "Error: "+err.Error())
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		if snap.State == StateRecording {
			sendNotification("tinyasr-note", fmt.Sprintf("Recording started (%s, %s)", snap.Lang, snap.AudioMode))
			fmt.Printf("recording (%s, %s)\n", snap.Lang, snap.AudioMode)
		} else {
			sendNotification("tinyasr-note", "Recording stopped: "+snap.LastNoteFile)
			fmt.Printf("idle (saved %s)\n", snap.LastNoteFile)
		}

	case "stop":
		_ = fs.Parse(os.Args[2:])
		cfg, err := LoadConfig(*cfgPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "load config: %v\n", err)
			os.Exit(1)
		}
		snap, err := callControlAPI(cfg, http.MethodPost, "/api/record/stop", nil)
		if err != nil {
			sendNotification("tinyasr-note", "Stop error: "+err.Error())
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("idle (saved %s)\n", snap.LastNoteFile)

	case "status":
		_ = fs.Parse(os.Args[2:])
		cfg, err := LoadConfig(*cfgPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "load config: %v\n", err)
			os.Exit(1)
		}
		snap, err := callControlAPI(cfg, http.MethodGet, "/api/status", nil)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		b, _ := json.MarshalIndent(snap, "", "  ")
		fmt.Println(string(b))

	case "watch":
		_ = fs.Parse(os.Args[2:])
		cfg, err := LoadConfig(*cfgPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "load config: %v\n", err)
			os.Exit(1)
		}
		if err := watchEvents(cfg); err != nil {
			fmt.Fprintf(os.Stderr, "watch error: %v\n", err)
			os.Exit(1)
		}

	case "summarize":
		_ = fs.Parse(os.Args[2:])
		if fs.NArg() < 1 {
			fmt.Fprintln(os.Stderr, "usage: tinyasr-note summarize <note.md>")
			os.Exit(2)
		}
		cfg, err := LoadConfig(*cfgPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "load config: %v\n", err)
			os.Exit(1)
		}
		notePath := fs.Arg(0)
		summary, err := SummarizeNoteFile(context.Background(), cfg.LLM, notePath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "summarize error: %v\n", err)
			os.Exit(1)
		}
		fmt.Println(summary)

	case "deploy-phone":
		repoRoot := fs.String("repo-root", detectRepoRoot(), "tinyasr repository root")
		_ = fs.Parse(os.Args[2:])
		cfg, err := LoadConfig(*cfgPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "load config: %v\n", err)
			os.Exit(1)
		}
		if _, err := DeployPhone(context.Background(), *repoRoot, cfg); err != nil {
			fmt.Fprintf(os.Stderr, "deploy failed: %v\n", err)
			os.Exit(1)
		}

	case "config-init":
		_ = fs.Parse(os.Args[2:])
		cfg := DefaultConfig()
		if err := SaveConfig(*cfgPath, cfg); err != nil {
			fmt.Fprintf(os.Stderr, "write config: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("wrote %s\n", *cfgPath)

	default:
		usage()
		os.Exit(2)
	}
}
