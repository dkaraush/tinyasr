package main

import (
	"bufio"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const phoneBaseDir = "/data/local/tmp/tinyasr"

var deployModelFiles = []string{
	"en-ru-uk.tzf.gz",
	"id-ms.tzf.gz",
	"silero_vad.onnx.gz",
	"tinypar.tpar.gz",
	"tinylid.bin.gz",
}

func adbArgs(serial string, args ...string) []string {
	if strings.TrimSpace(serial) != "" {
		return append([]string{"-s", strings.TrimSpace(serial)}, args...)
	}
	return args
}

func DetectADBSerial(ctx context.Context, preferred string) (string, error) {
	if strings.TrimSpace(preferred) != "" {
		return strings.TrimSpace(preferred), nil
	}
	cmd := exec.CommandContext(ctx, "adb", "devices")
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("adb devices: %w", err)
	}
	sc := bufio.NewScanner(strings.NewReader(string(out)))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "List of devices") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[1] == "device" {
			return fields[0], nil
		}
	}
	return "", errors.New("no authorized Android device connected via adb")
}

func SetupADBForward(ctx context.Context, serial, workerAddr string) error {
	_, port, err := net.SplitHostPort(workerAddr)
	if err != nil {
		return fmt.Errorf("invalid worker_addr %q: %w", workerAddr, err)
	}
	spec := "tcp:" + port
	cmd := exec.CommandContext(ctx, "adb", adbArgs(serial, "forward", spec, spec)...)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("adb forward failed: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	return nil
}

func SetupADBReverse(ctx context.Context, serial, listenAddr string) error {
	_, port, err := net.SplitHostPort(listenAddr)
	if err != nil {
		return fmt.Errorf("invalid listen_addr %q: %w", listenAddr, err)
	}
	spec := "tcp:" + port
	cmd := exec.CommandContext(ctx, "adb", adbArgs(serial, "reverse", spec, spec)...)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("adb reverse failed: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	return nil
}

func PingWorker(ctx context.Context, workerAddr string) (WorkerEvent, error) {
	var ev WorkerEvent
	d := net.Dialer{Timeout: 2 * time.Second}
	conn, err := d.DialContext(ctx, "tcp", workerAddr)
	if err != nil {
		return ev, err
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(3 * time.Second))
	if err := WriteFrame(conn, CmdPing, nil); err != nil {
		return ev, err
	}
	line, err := bufio.NewReader(conn).ReadBytes('\n')
	if err != nil {
		return ev, err
	}
	if err := json.Unmarshal(line, &ev); err != nil {
		return ev, err
	}
	return ev, nil
}

func StartPhoneWorker(ctx context.Context, serial, workerAddr, defaultLang string, beam int) error {
	_, port, err := net.SplitHostPort(workerAddr)
	if err != nil {
		return err
	}
	if defaultLang == "auto" || defaultLang == "" {
		defaultLang = "en"
	}
	if beam < 1 || beam > 4 {
		beam = 2
	}
	shellCmd := fmt.Sprintf(
		"mkdir -p %s && (setsid /system/bin/taskset f0 %s/tinyasr-worker --bind 127.0.0.1:%s --models-dir %s/models --threads 4 --default-lang %s --beam %d --low-cpu > %s/worker.log 2>&1 < /dev/null &) ; sleep 0.2",
		phoneBaseDir, phoneBaseDir, port, phoneBaseDir, defaultLang, beam, phoneBaseDir,
	)
	runCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "adb", adbArgs(serial, "shell", shellCmd)...)
	cmd.Stdin = nil
	cmd.Stdout = nil
	cmd.Stderr = nil
	if err := cmd.Run(); err != nil && !errors.Is(runCtx.Err(), context.DeadlineExceeded) {
		return fmt.Errorf("start phone worker: %w", err)
	}
	return nil
}

func EnsureWorker(ctx context.Context, cfg Config) (WorkerEvent, string, error) {
	serial, err := DetectADBSerial(ctx, cfg.ADBSerial)
	if err != nil {
		return WorkerEvent{}, "", err
	}
	if err := SetupADBForward(ctx, serial, cfg.WorkerAddr); err != nil {
		return WorkerEvent{}, serial, err
	}
	if err := SetupADBReverse(ctx, serial, cfg.ListenAddr); err != nil {
		fmt.Fprintf(os.Stderr, "warning: %v\n", err)
	}
	if pong, err := PingWorker(ctx, cfg.WorkerAddr); err == nil {
		return pong, serial, nil
	}
	if err := StartPhoneWorker(ctx, serial, cfg.WorkerAddr, cfg.DefaultLang, cfg.Beam); err != nil {
		return WorkerEvent{}, serial, err
	}
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if pong, err := PingWorker(ctx, cfg.WorkerAddr); err == nil {
			return pong, serial, nil
		}
		select {
		case <-ctx.Done():
			return WorkerEvent{}, serial, ctx.Err()
		case <-time.After(350 * time.Millisecond):
		}
	}
	return WorkerEvent{}, serial, errors.New("timed out waiting for tinyasr-worker on Mi A2 (check /data/local/tmp/tinyasr/worker.log)")
}

func gunzipToFile(srcPath, dstPath string) error {
	in, err := os.Open(srcPath)
	if err != nil {
		return err
	}
	defer in.Close()
	gz, err := gzip.NewReader(in)
	if err != nil {
		return fmt.Errorf("gzip %s: %w", srcPath, err)
	}
	defer gz.Close()
	out, err := os.Create(dstPath)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, gz); err != nil {
		_ = out.Close()
		return err
	}
	return out.Close()
}

func DeployPhone(ctx context.Context, repoRoot string, cfg Config) (WorkerEvent, error) {
	workerBin := filepath.Join(repoRoot, "target", "aarch64-unknown-linux-musl", "release", "tinyasr-worker")
	if _, err := os.Stat(workerBin); err != nil {
		return WorkerEvent{}, fmt.Errorf("missing built worker %s (run cargo build --release --target aarch64-unknown-linux-musl --bin tinyasr-worker): %w", workerBin, err)
	}
	serial, err := DetectADBSerial(ctx, cfg.ADBSerial)
	if err != nil {
		return WorkerEvent{}, err
	}
	fmt.Printf("Using ADB device: %s\n", serial)

	// Stop any old worker cleanly before replacing the binary.
	killCmd := exec.CommandContext(ctx, "adb", adbArgs(serial, "shell", "pkill -x tinyasr-worker || true")...)
	_, _ = killCmd.CombinedOutput()
	time.Sleep(300 * time.Millisecond)

	mkdirCmd := exec.CommandContext(ctx, "adb", adbArgs(serial, "shell", "mkdir -p "+phoneBaseDir+"/models")...)
	if out, err := mkdirCmd.CombinedOutput(); err != nil {
		return WorkerEvent{}, fmt.Errorf("mkdir on phone: %w (%s)", err, strings.TrimSpace(string(out)))
	}

	fmt.Println("Pushing tinyasr-worker binary...")
	pushBin := exec.CommandContext(ctx, "adb", adbArgs(serial, "push", workerBin, phoneBaseDir+"/tinyasr-worker")...)
	if out, err := pushBin.CombinedOutput(); err != nil {
		return WorkerEvent{}, fmt.Errorf("push binary: %w (%s)", err, strings.TrimSpace(string(out)))
	}
	chmodCmd := exec.CommandContext(ctx, "adb", adbArgs(serial, "shell", "chmod 755 "+phoneBaseDir+"/tinyasr-worker")...)
	if out, err := chmodCmd.CombinedOutput(); err != nil {
		return WorkerEvent{}, fmt.Errorf("chmod binary: %w (%s)", err, strings.TrimSpace(string(out)))
	}

	tmpDir, err := os.MkdirTemp("", "tinyasr-models-*")
	if err != nil {
		return WorkerEvent{}, err
	}
	defer os.RemoveAll(tmpDir)

	for _, gzName := range deployModelFiles {
		src := filepath.Join(repoRoot, "models", gzName)
		outName := strings.TrimSuffix(gzName, ".gz")
		dst := filepath.Join(tmpDir, outName)
		fmt.Printf("Unpacking %s -> %s...\n", gzName, outName)
		if err := gunzipToFile(src, dst); err != nil {
			return WorkerEvent{}, err
		}
		fmt.Printf("Pushing %s to Mi A2...\n", outName)
		pushModel := exec.CommandContext(ctx, "adb", adbArgs(serial, "push", dst, phoneBaseDir+"/models/"+outName)...)
		if out, err := pushModel.CombinedOutput(); err != nil {
			return WorkerEvent{}, fmt.Errorf("push %s: %w (%s)", outName, err, strings.TrimSpace(string(out)))
		}
	}

	apkPath := filepath.Join(repoRoot, "bin", "tinyasr-note.apk")
	if _, err := os.Stat(apkPath); err == nil {
		fmt.Println("Installing tinyasr-note.apk on Mi A2...")
		instCmd := exec.CommandContext(ctx, "adb", adbArgs(serial, "install", "-r", apkPath)...)
		if out, err := instCmd.CombinedOutput(); err != nil {
			fmt.Fprintf(os.Stderr, "warning: apk install failed: %v (%s)\n", err, strings.TrimSpace(string(out)))
		}
	}

	cfg.ADBSerial = serial
	pong, _, err := EnsureWorker(ctx, cfg)
	if err != nil {
		return WorkerEvent{}, err
	}
	fmt.Printf("Mi A2 worker online! RSS: %.1f MB\n", float64(pong.RSSKB)/1024.0)
	return pong, nil
}
