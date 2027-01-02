package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

//go:embed ui.html
var uiHTML []byte

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}

func safeNotePath(notesDir, name, ext string) (string, error) {
	name = strings.TrimSpace(name)
	if name == "" || strings.Contains(name, "/") || strings.Contains(name, `\`) || strings.Contains(name, "..") {
		return "", errors.New("invalid filename")
	}
	if !strings.HasSuffix(strings.ToLower(name), ext) {
		return "", fmt.Errorf("expected %s file", ext)
	}
	baseAbs, err := filepath.Abs(notesDir)
	if err != nil {
		return "", err
	}
	targetAbs, err := filepath.Abs(filepath.Join(baseAbs, name))
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(baseAbs, targetAbs)
	if err != nil || rel == "." || strings.HasPrefix(rel, "..") || strings.Contains(rel, string(filepath.Separator)) {
		return "", errors.New("path escapes notes directory")
	}
	return targetAbs, nil
}

func newHTTPHandler(rec *Recorder) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(uiHTML)
	})

	mux.HandleFunc("GET /live", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(uiHTML)
	})

	mux.HandleFunc("GET /api/status", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, rec.Status())
	})

	mux.HandleFunc("GET /api/events", func(w http.ResponseWriter, r *http.Request) {
		flusher, ok := w.(http.Flusher)
		if !ok {
			writeErr(w, http.StatusInternalServerError, "streaming unsupported")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")

		ch := rec.Subscribe()
		defer rec.Unsubscribe(ch)

		// Push initial state immediately.
		if initBytes, err := json.Marshal(rec.Status()); err == nil {
			fmt.Fprintf(w, "data: %s\n\n", initBytes)
			flusher.Flush()
		}
		ticker := time.NewTicker(15 * time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-r.Context().Done():
				return
			case msg, ok := <-ch:
				if !ok {
					return
				}
				fmt.Fprintf(w, "data: %s\n\n", msg)
				flusher.Flush()
			case <-ticker.C:
				fmt.Fprint(w, ": ping\n\n")
				flusher.Flush()
			}
		}
	})

	mux.HandleFunc("POST /api/record/start", func(w http.ResponseWriter, r *http.Request) {
		var req StartRequest
		if r.Body != nil {
			_ = json.NewDecoder(io.LimitReader(r.Body, 16*1024)).Decode(&req)
		}
		snap, err := rec.Start(r.Context(), req)
		if err != nil {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, snap)
	})

	mux.HandleFunc("POST /api/record/stop", func(w http.ResponseWriter, r *http.Request) {
		snap, err := rec.Stop(r.Context())
		if err != nil {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, snap)
	})

	mux.HandleFunc("POST /api/record/toggle", func(w http.ResponseWriter, r *http.Request) {
		var req StartRequest
		if r.Body != nil {
			_ = json.NewDecoder(io.LimitReader(r.Body, 16*1024)).Decode(&req)
		}
		snap, err := rec.Toggle(r.Context(), req)
		if err != nil {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, snap)
	})

	mux.HandleFunc("GET /api/notes", func(w http.ResponseWriter, r *http.Request) {
		notes, err := ListNotes(rec.GetConfig().NotesDir)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, notes)
	})

	mux.HandleFunc("GET /api/notes/file/{name}", func(w http.ResponseWriter, r *http.Request) {
		path, err := safeNotePath(rec.GetConfig().NotesDir, r.PathValue("name"), ".md")
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		data, err := os.ReadFile(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				writeErr(w, http.StatusNotFound, "note not found")
				return
			}
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		w.Header().Set("Content-Type", "text/markdown; charset=utf-8")
		_, _ = w.Write(data)
	})

	mux.HandleFunc("GET /api/notes/audio/{name}", func(w http.ResponseWriter, r *http.Request) {
		path, err := safeNotePath(rec.GetConfig().NotesDir, r.PathValue("name"), ".opus")
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		f, err := os.Open(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				writeErr(w, http.StatusNotFound, "audio not found")
				return
			}
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		defer f.Close()
		info, err := f.Stat()
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		w.Header().Set("Content-Type", "audio/ogg")
		http.ServeContent(w, r, info.Name(), info.ModTime(), f)
	})

	mux.HandleFunc("POST /api/notes/summarize", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Name string `json:"name"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 16*1024)).Decode(&req); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid JSON")
			return
		}
		path, err := safeNotePath(rec.GetConfig().NotesDir, req.Name, ".md")
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), 100*time.Second)
		defer cancel()
		summary, err := SummarizeNoteFile(ctx, rec.GetConfig().LLM, path)
		if err != nil {
			writeErr(w, http.StatusBadGateway, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"name": req.Name, "summary": summary})
	})

	mux.HandleFunc("GET /api/config", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, rec.GetConfig().Public())
	})

	mux.HandleFunc("POST /api/config", func(w http.ResponseWriter, r *http.Request) {
		var patch struct {
			AudioMode   *string `json:"audio_mode"`
			DefaultLang *string `json:"default_lang"`
			Beam        *int    `json:"beam"`
			KeepAudio   *bool   `json:"keep_audio"`
			NotesDir    *string `json:"notes_dir"`
			ADBSerial   *string `json:"adb_serial"`
			LLM         *struct {
				BaseURL       *string `json:"base_url"`
				APIKey        *string `json:"api_key"`
				ClearAPIKey   bool    `json:"clear_api_key"`
				Model         *string `json:"model"`
				AutoSummarize *bool   `json:"auto_summarize"`
				SystemPrompt  *string `json:"system_prompt"`
			} `json:"llm"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 64*1024)).Decode(&patch); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid JSON")
			return
		}
		cfg := rec.GetConfig()
		if patch.AudioMode != nil {
			cfg.AudioMode = *patch.AudioMode
		}
		if patch.DefaultLang != nil {
			cfg.DefaultLang = *patch.DefaultLang
		}
		if patch.Beam != nil {
			cfg.Beam = *patch.Beam
		}
		if patch.KeepAudio != nil {
			cfg.KeepAudio = *patch.KeepAudio
		}
		if patch.NotesDir != nil {
			cfg.NotesDir = *patch.NotesDir
		}
		if patch.ADBSerial != nil {
			cfg.ADBSerial = *patch.ADBSerial
		}
		if patch.LLM != nil {
			if patch.LLM.BaseURL != nil {
				cfg.LLM.BaseURL = *patch.LLM.BaseURL
			}
			if patch.LLM.ClearAPIKey {
				cfg.LLM.APIKey = ""
			} else if patch.LLM.APIKey != nil && strings.TrimSpace(*patch.LLM.APIKey) != "" {
				cfg.LLM.APIKey = strings.TrimSpace(*patch.LLM.APIKey)
			}
			if patch.LLM.Model != nil {
				cfg.LLM.Model = *patch.LLM.Model
			}
			if patch.LLM.AutoSummarize != nil {
				cfg.LLM.AutoSummarize = *patch.LLM.AutoSummarize
			}
			if patch.LLM.SystemPrompt != nil {
				cfg.LLM.SystemPrompt = *patch.LLM.SystemPrompt
			}
		}
		if err := rec.UpdateConfig(cfg); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, rec.GetConfig().Public())
	})

	return mux
}

func keepADBReverse(listenAddr, preferredSerial string) {
	run := func() {
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
		defer cancel()
		serial, err := DetectADBSerial(ctx, preferredSerial)
		if err != nil {
			return
		}
		_ = SetupADBReverse(ctx, serial, listenAddr)
	}
	run()
	go func() {
		ticker := time.NewTicker(15 * time.Second)
		defer ticker.Stop()
		for range ticker.C {
			run()
		}
	}()
}

func Serve(cfgPath string, cfg Config) error {
	rec := NewRecorder(cfgPath, cfg)
	keepADBReverse(cfg.ListenAddr, cfg.ADBSerial)
	if err := StartTray(rec); err != nil {
		fmt.Printf("tray warning: %v\n", err)
	}
	srv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           newHTTPHandler(rec),
		ReadHeaderTimeout: 10 * time.Second,
	}
	fmt.Printf("tinyasr-note listening on http://%s (notes=%s, worker=%s)\n", cfg.ListenAddr, cfg.NotesDir, cfg.WorkerAddr)
	return srv.ListenAndServe()
}
