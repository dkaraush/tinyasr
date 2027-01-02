package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestFrameRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	want := []byte("lang=auto\nbeam=2\n")
	if err := WriteFrame(&buf, CmdStart, want); err != nil {
		t.Fatalf("WriteFrame: %v", err)
	}
	cmd, got, err := ReadFrame(&buf)
	if err != nil {
		t.Fatalf("ReadFrame: %v", err)
	}
	if cmd != CmdStart || !bytes.Equal(got, want) {
		t.Fatalf("got (%x, %q), want (%x, %q)", cmd, got, CmdStart, want)
	}
}

func TestRenderAndUpsertSummary(t *testing.T) {
	words := []Word{
		{Text: "Hello", Start: 0.5, End: 1.0},
		{Text: "team.", Start: 1.1, End: 1.5},
		{Text: "\n\n", Start: 1.5, End: 1.5},
		{Text: "Halo", Start: 2.0, End: 2.4},
		{Text: "semuanya.", Start: 2.5, End: 3.1},
	}
	md := renderNoteMarkdown("Weekly Sync", time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC), "en", 12, "desktop_and_mic", "2027-01-02_weekly-sync.opus", words)
	if !strings.Contains(md, `audio_file: "2027-01-02_weekly-sync.opus"`) {
		t.Fatalf("missing audio_file frontmatter:\n%s", md)
	}
	if !strings.Contains(md, "**[00:00]** Hello team.") || !strings.Contains(md, "**[00:02]** Halo semuanya.") {
		t.Fatalf("missing timestamped paragraphs:\n%s", md)
	}

	once := upsertSummarySection(md, "### Overview\nFirst summary.")
	twice := upsertSummarySection(once, "### Overview\nSecond summary.")
	if strings.Count(twice, "## Summary\n") != 1 {
		t.Fatalf("expected exactly one Summary section:\n%s", twice)
	}
	if !strings.Contains(twice, "Second summary.") || strings.Contains(twice, "First summary.") {
		t.Fatalf("summary was not replaced cleanly:\n%s", twice)
	}
	if strings.Index(twice, "## Summary") >= strings.Index(twice, "## Transcript") {
		t.Fatalf("Summary must appear before Transcript:\n%s", twice)
	}
}

func TestSummarizeNoteFileOpenAICompat(t *testing.T) {
	var gotAuth string
	var gotModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		gotAuth = r.Header.Get("Authorization")
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode req: %v", err)
		}
		gotModel = req.Model
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]string{"content": "### Overview\nTest summary OK."}},
			},
		})
	}))
	defer srv.Close()

	dir := t.TempDir()
	notePath := filepath.Join(dir, "test.md")
	content := "# Test\n\n## Transcript\n\n**[00:00]** Discussed release plan.\n"
	if err := os.WriteFile(notePath, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg := LLMConfig{BaseURL: srv.URL, APIKey: "sk-test-1234", Model: "gpt-4o-mini"}
	sum, err := SummarizeNoteFile(context.Background(), cfg, notePath)
	if err != nil {
		t.Fatalf("SummarizeNoteFile: %v", err)
	}
	if gotAuth != "Bearer sk-test-1234" || gotModel != "gpt-4o-mini" {
		t.Fatalf("unexpected request auth=%q model=%q", gotAuth, gotModel)
	}
	if !strings.Contains(sum, "Test summary OK.") {
		t.Fatalf("unexpected summary: %q", sum)
	}
	updated, err := os.ReadFile(notePath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(updated), "## Summary\n\n### Overview\nTest summary OK.") {
		t.Fatalf("note not updated:\n%s", updated)
	}
}

func TestSafeNotePathAndIdleGate(t *testing.T) {
	dir := t.TempDir()
	if _, err := safeNotePath(dir, "../secret.md", ".md"); err == nil {
		t.Fatal("expected traversal rejection")
	}
	if _, err := safeNotePath(dir, "sub/a.md", ".md"); err == nil {
		t.Fatal("expected subdir rejection")
	}
	if _, err := safeNotePath(dir, "a.opus", ".md"); err == nil {
		t.Fatal("expected extension mismatch rejection")
	}

	cfg := DefaultConfig()
	cfg.NotesDir = dir
	cfg.LLM.APIKey = "sk-super-secret-key"
	rec := NewRecorder(filepath.Join(dir, "cfg.json"), cfg)
	h := newHTTPHandler(rec)

	// Idle gate: stop must fail while idle.
	rr := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/api/record/stop", nil)
	h.ServeHTTP(rr, req)
	if rr.Code != http.StatusConflict {
		t.Fatalf("expected 409 on stop while idle, got %d", rr.Code)
	}

	// Config endpoint must mask API key.
	rr2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodGet, "/api/config", nil)
	h.ServeHTTP(rr2, req2)
	if strings.Contains(rr2.Body.String(), "sk-super-secret-key") {
		t.Fatalf("API key leaked in /api/config: %s", rr2.Body.String())
	}

	// Traversal blocked over HTTP.
	rr3 := httptest.NewRecorder()
	req3 := httptest.NewRequest(http.MethodGet, "/api/notes/file/..%2Fcfg.json", nil)
	h.ServeHTTP(rr3, req3)
	if rr3.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on path traversal, got %d", rr3.Code)
	}
}
