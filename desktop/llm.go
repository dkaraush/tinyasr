package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

type chatRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	Temperature float64       `json:"temperature"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

func normalizeChatURL(baseURL string) (string, error) {
	u := strings.TrimSpace(baseURL)
	if u == "" {
		return "", errors.New("LLM base_url is not configured")
	}
	u = strings.TrimRight(u, "/")
	if strings.HasSuffix(u, "/chat/completions") {
		return u, nil
	}
	if strings.HasSuffix(u, "/v1") || strings.Contains(u, "/v1/") {
		return u + "/chat/completions", nil
	}
	return u + "/v1/chat/completions", nil
}

func SummarizeTranscript(ctx context.Context, cfg LLMConfig, transcript string) (string, error) {
	transcript = strings.TrimSpace(transcript)
	if transcript == "" {
		return "", errors.New("transcript is empty")
	}
	endpoint, err := normalizeChatURL(cfg.BaseURL)
	if err != nil {
		return "", err
	}
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		return "", errors.New("LLM model is not configured")
	}
	prompt := strings.TrimSpace(cfg.SystemPrompt)
	if prompt == "" {
		prompt = DefaultSystemPrompt
	}

	reqBody := chatRequest{
		Model: model,
		Messages: []chatMessage{
			{Role: "system", Content: prompt},
			{Role: "user", Content: "Summarize this meeting transcript:\n\n" + transcript},
		},
		Temperature: 0.2,
	}
	raw, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}

	httpCtx, cancel := context.WithTimeout(ctx, 90*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(httpCtx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if key := strings.TrimSpace(cfg.APIKey); key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}

	client := &http.Client{Timeout: 90 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("llm request failed: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if err != nil {
		return "", fmt.Errorf("read llm response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("llm returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var parsed chatResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return "", fmt.Errorf("parse llm response: %w", err)
	}
	if parsed.Error != nil && parsed.Error.Message != "" {
		return "", fmt.Errorf("llm error: %s", parsed.Error.Message)
	}
	if len(parsed.Choices) == 0 {
		return "", errors.New("llm returned no choices")
	}
	summary := strings.TrimSpace(parsed.Choices[0].Message.Content)
	if summary == "" {
		return "", errors.New("llm returned empty summary")
	}
	return summary, nil
}

func extractTranscriptSection(markdown string) string {
	idx := strings.Index(markdown, "## Transcript")
	if idx < 0 {
		// Fall back to body after YAML frontmatter.
		if strings.HasPrefix(markdown, "---\n") {
			if end := strings.Index(markdown[4:], "\n---\n"); end >= 0 {
				return strings.TrimSpace(markdown[4+end+5:])
			}
		}
		return strings.TrimSpace(markdown)
	}
	rest := markdown[idx+len("## Transcript"):]
	return strings.TrimSpace(rest)
}

func upsertSummarySection(markdown, summary string) string {
	block := "## Summary\n\n" + strings.TrimSpace(summary) + "\n\n"
	sumIdx := strings.Index(markdown, "## Summary\n")
	txIdx := strings.Index(markdown, "## Transcript")

	if sumIdx >= 0 && txIdx > sumIdx {
		return markdown[:sumIdx] + block + markdown[txIdx:]
	}
	if txIdx >= 0 {
		return markdown[:txIdx] + block + markdown[txIdx:]
	}
	return strings.TrimRight(markdown, "\n") + "\n\n" + strings.TrimRight(block, "\n") + "\n"
}

func SummarizeNoteFile(ctx context.Context, cfg LLMConfig, notePath string) (string, error) {
	raw, err := os.ReadFile(notePath)
	if err != nil {
		return "", err
	}
	content := string(raw)
	transcript := extractTranscriptSection(content)
	if transcript == "" {
		return "", errors.New("note has no transcript text")
	}
	summary, err := SummarizeTranscript(ctx, cfg, transcript)
	if err != nil {
		return "", err
	}
	updated := upsertSummarySection(content, summary)
	tmp := notePath + ".tmp"
	if err := os.WriteFile(tmp, []byte(updated), 0o600); err != nil {
		return "", err
	}
	if err := os.Rename(tmp, notePath); err != nil {
		_ = os.Remove(tmp)
		return "", err
	}
	return summary, nil
}
