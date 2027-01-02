package main

import (
	"encoding/binary"
	"fmt"
	"io"
)

const (
	CmdPing  byte = 0x00
	CmdStart byte = 0x01
	CmdAudio byte = 0x02
	CmdStop  byte = 0x03
)

type Word struct {
	Text  string  `json:"text"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Join  bool    `json:"join,omitempty"`
}

type WorkerEvent struct {
	Type     string  `json:"type"`
	Lang     string  `json:"lang,omitempty"`
	Prob     float64 `json:"prob,omitempty"`
	Auto     bool    `json:"auto,omitempty"`
	Beam     int     `json:"beam,omitempty"`
	RSSKB    uint64  `json:"rss_kb,omitempty"`
	AudioSec float64 `json:"audio_sec,omitempty"`
	Message  string  `json:"message,omitempty"`
	Words    []Word  `json:"words,omitempty"`
	Open     []Word  `json:"open,omitempty"`
	Tail     []Word  `json:"tail,omitempty"`
	At       float64 `json:"at,omitempty"`
	P        float64 `json:"p,omitempty"`
}

func WriteFrame(w io.Writer, cmd byte, payload []byte) error {
	var hdr [5]byte
	hdr[0] = cmd
	binary.LittleEndian.PutUint32(hdr[1:5], uint32(len(payload)))
	if _, err := w.Write(hdr[:]); err != nil {
		return fmt.Errorf("write frame header: %w", err)
	}
	if len(payload) > 0 {
		if _, err := w.Write(payload); err != nil {
			return fmt.Errorf("write frame payload: %w", err)
		}
	}
	return nil
}

func ReadFrame(r io.Reader) (byte, []byte, error) {
	var hdr [5]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return 0, nil, err
	}
	cmd := hdr[0]
	n := binary.LittleEndian.Uint32(hdr[1:5])
	if n > 16*1024*1024 {
		return 0, nil, fmt.Errorf("frame too large: %d", n)
	}
	var payload []byte
	if n > 0 {
		payload = make([]byte, n)
		if _, err := io.ReadFull(r, payload); err != nil {
			return 0, nil, err
		}
	}
	return cmd, payload, nil
}
