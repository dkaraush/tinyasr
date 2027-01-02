package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

const DefaultSystemPrompt = `You are a concise meeting note summarizer. Write the summary in the same language as the transcript (English or Bahasa Indonesia; if mixed, use the dominant language). Respond strictly in Markdown with these sections:
### Overview
(2-3 sentences)
### Key Points
- (concise bullets)
### Decisions
- (bullets, or "- None recorded")
### Action Items
- [ ] (owner if named, task, and due date if mentioned; or "- None recorded")`

type LLMConfig struct {
	BaseURL       string `json:"base_url"`
	APIKey        string `json:"api_key"`
	Model         string `json:"model"`
	AutoSummarize bool   `json:"auto_summarize"`
	SystemPrompt  string `json:"system_prompt"`
}

type Config struct {
	ListenAddr  string    `json:"listen_addr"`
	WorkerAddr  string    `json:"worker_addr"`
	NotesDir    string    `json:"notes_dir"`
	AudioMode   string    `json:"audio_mode"`   // desktop_and_mic | desktop_only | mic_only
	DefaultLang string    `json:"default_lang"` // auto | en | id
	Beam        int       `json:"beam"`         // 1..4
	KeepAudio   bool      `json:"keep_audio"`
	ADBSerial   string    `json:"adb_serial"`
	LLM         LLMConfig `json:"llm"`
}

type PublicConfig struct {
	ListenAddr  string    `json:"listen_addr"`
	WorkerAddr  string    `json:"worker_addr"`
	NotesDir    string    `json:"notes_dir"`
	AudioMode   string    `json:"audio_mode"`
	DefaultLang string    `json:"default_lang"`
	Beam        int       `json:"beam"`
	KeepAudio   bool      `json:"keep_audio"`
	ADBSerial   string    `json:"adb_serial"`
	LLM         PublicLLM `json:"llm"`
}

type PublicLLM struct {
	BaseURL       string `json:"base_url"`
	APIKeySet     bool   `json:"api_key_set"`
	APIKeyMasked  string `json:"api_key_masked"`
	Model         string `json:"model"`
	AutoSummarize bool   `json:"auto_summarize"`
	SystemPrompt  string `json:"system_prompt"`
}

func defaultConfigPath() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "config.json"
	}
	return filepath.Join(home, ".config", "tinyasr-note", "config.json")
}

func defaultNotesDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "meeting-notes"
	}
	return filepath.Join(home, "Documents", "meeting-notes")
}

func DefaultConfig() Config {
	return Config{
		ListenAddr:  "127.0.0.1:8765",
		WorkerAddr:  "127.0.0.1:8766",
		NotesDir:    defaultNotesDir(),
		AudioMode:   "desktop_and_mic",
		DefaultLang: "auto",
		Beam:        2,
		KeepAudio:   true,
		ADBSerial:   "",
		LLM: LLMConfig{
			BaseURL:       "",
			APIKey:        "",
			Model:         "",
			AutoSummarize: false,
			SystemPrompt:  DefaultSystemPrompt,
		},
	}
}

func expandHome(p string) string {
	if p == "" || !strings.HasPrefix(p, "~") {
		return p
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return p
	}
	if p == "~" {
		return home
	}
	if strings.HasPrefix(p, "~/") {
		return filepath.Join(home, p[2:])
	}
	return p
}

func normalizeConfig(cfg *Config) {
	def := DefaultConfig()
	if strings.TrimSpace(cfg.ListenAddr) == "" {
		cfg.ListenAddr = def.ListenAddr
	}
	if strings.TrimSpace(cfg.WorkerAddr) == "" {
		cfg.WorkerAddr = def.WorkerAddr
	}
	if strings.TrimSpace(cfg.NotesDir) == "" {
		cfg.NotesDir = def.NotesDir
	}
	cfg.NotesDir = expandHome(cfg.NotesDir)
	switch cfg.AudioMode {
	case "desktop_and_mic", "desktop_only", "mic_only":
	default:
		cfg.AudioMode = def.AudioMode
	}
	switch strings.ToLower(strings.TrimSpace(cfg.DefaultLang)) {
	case "auto", "en", "id":
		cfg.DefaultLang = strings.ToLower(strings.TrimSpace(cfg.DefaultLang))
	default:
		cfg.DefaultLang = def.DefaultLang
	}
	if cfg.Beam < 1 || cfg.Beam > 4 {
		cfg.Beam = def.Beam
	}
	if strings.TrimSpace(cfg.LLM.SystemPrompt) == "" {
		cfg.LLM.SystemPrompt = DefaultSystemPrompt
	}
}

func applyEnvOverrides(cfg *Config) {
	if v := strings.TrimSpace(os.Getenv("TINYASR_LLM_BASE_URL")); v != "" {
		cfg.LLM.BaseURL = v
	}
	if v := strings.TrimSpace(os.Getenv("TINYASR_LLM_API_KEY")); v != "" {
		cfg.LLM.APIKey = v
	} else if cfg.LLM.APIKey == "" {
		if v := strings.TrimSpace(os.Getenv("OPENAI_API_KEY")); v != "" {
			cfg.LLM.APIKey = v
		}
	}
	if v := strings.TrimSpace(os.Getenv("TINYASR_LLM_MODEL")); v != "" {
		cfg.LLM.Model = v
	}
}

func LoadConfig(path string) (Config, error) {
	cfg := DefaultConfig()
	if path == "" {
		path = defaultConfigPath()
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			normalizeConfig(&cfg)
			applyEnvOverrides(&cfg)
			return cfg, nil
		}
		return cfg, err
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return cfg, err
	}
	normalizeConfig(&cfg)
	applyEnvOverrides(&cfg)
	return cfg, nil
}

func SaveConfig(path string, cfg Config) error {
	if path == "" {
		path = defaultConfigPath()
	}
	normalizeConfig(&cfg)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func maskKey(k string) string {
	k = strings.TrimSpace(k)
	if k == "" {
		return ""
	}
	if len(k) <= 8 {
		return "****"
	}
	return k[:4] + "****" + k[len(k)-4:]
}

func (c Config) Public() PublicConfig {
	return PublicConfig{
		ListenAddr:  c.ListenAddr,
		WorkerAddr:  c.WorkerAddr,
		NotesDir:    c.NotesDir,
		AudioMode:   c.AudioMode,
		DefaultLang: c.DefaultLang,
		Beam:        c.Beam,
		KeepAudio:   c.KeepAudio,
		ADBSerial:   c.ADBSerial,
		LLM: PublicLLM{
			BaseURL:       c.LLM.BaseURL,
			APIKeySet:     strings.TrimSpace(c.LLM.APIKey) != "",
			APIKeyMasked:  maskKey(c.LLM.APIKey),
			Model:         c.LLM.Model,
			AutoSummarize: c.LLM.AutoSummarize,
			SystemPrompt:  c.LLM.SystemPrompt,
		},
	}
}
