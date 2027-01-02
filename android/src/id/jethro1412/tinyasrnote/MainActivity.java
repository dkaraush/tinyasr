package id.jethro1412.tinyasrnote;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.ForegroundColorSpan;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

public class MainActivity extends Activity {
    private static final String TAG = "TinyASRNote";
    private static final String EVENTS_URL = "http://127.0.0.1:8765/api/events";

    private static final int COLOR_BG = Color.parseColor("#0F1115");
    private static final int COLOR_CARD = Color.parseColor("#171A21");
    private static final int COLOR_TEXT = Color.parseColor("#E8ECF3");
    private static final int COLOR_MUTED = Color.parseColor("#9AA3B2");
    private static final int COLOR_IDLE = Color.parseColor("#2A303C");
    private static final int COLOR_REC = Color.parseColor("#D94848");
    private static final int COLOR_FIN = Color.parseColor("#4C8BF5");
    private static final int COLOR_OFFLINE = Color.parseColor("#4A3620");

    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private volatile boolean running = false;
    private Thread streamThread;
    private volatile HttpURLConnection activeConn;

    private TextView badgeView;
    private GradientDrawable badgeBg;
    private TextView metaView;
    private TextView titleView;
    private TextView transcriptView;
    private ScrollView scrollView;

    private String currentState = "connecting";
    private double baseElapsedSec = 0.0;
    private long stateReceivedAtMs = 0L;
    private String lastMeta = "Connect USB & run tinyasr-note serve on PC";
    private String lastTitle = "";
    private String lastTranscript = "";
    private String lastPartial = "";

    private final Runnable tickRunnable = new Runnable() {
        @Override
        public void run() {
            if (!running) {
                return;
            }
            if ("recording".equals(currentState)) {
                updateBadge();
            }
            mainHandler.postDelayed(this, 1000L);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(COLOR_BG);
        int pad = dp(16);
        root.setPadding(pad, pad, pad, pad);

        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable headerBg = new GradientDrawable();
        headerBg.setColor(COLOR_CARD);
        headerBg.setCornerRadius(dp(12));
        headerBg.setStroke(dp(1), Color.parseColor("#262B36"));
        header.setBackground(headerBg);
        int hPad = dp(14);
        header.setPadding(hPad, dp(12), hPad, dp(12));

        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);

        badgeView = new TextView(this);
        badgeView.setTextColor(Color.WHITE);
        badgeView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        badgeView.setTypeface(Typeface.DEFAULT_BOLD);
        badgeBg = new GradientDrawable();
        badgeBg.setCornerRadius(dp(999));
        badgeBg.setColor(COLOR_OFFLINE);
        badgeView.setBackground(badgeBg);
        badgeView.setPadding(dp(12), dp(5), dp(12), dp(5));
        badgeView.setText("CONNECTING");
        topRow.addView(badgeView);

        titleView = new TextView(this);
        titleView.setTextColor(COLOR_TEXT);
        titleView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        titleView.setTypeface(Typeface.DEFAULT_BOLD);
        titleView.setPadding(dp(10), 0, 0, 0);
        titleView.setSingleLine(true);
        topRow.addView(titleView, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.0f));

        header.addView(topRow);

        metaView = new TextView(this);
        metaView.setTextColor(COLOR_MUTED);
        metaView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        metaView.setPadding(0, dp(8), 0, 0);
        metaView.setText(lastMeta);
        header.addView(metaView);

        LinearLayout.LayoutParams headerLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        headerLp.bottomMargin = dp(12);
        root.addView(header, headerLp);

        scrollView = new ScrollView(this);
        GradientDrawable bodyBg = new GradientDrawable();
        bodyBg.setColor(Color.parseColor("#0B0D11"));
        bodyBg.setCornerRadius(dp(12));
        bodyBg.setStroke(dp(1), Color.parseColor("#262B36"));
        scrollView.setBackground(bodyBg);
        scrollView.setPadding(hPad, hPad, hPad, hPad);

        transcriptView = new TextView(this);
        transcriptView.setTextColor(COLOR_MUTED);
        transcriptView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19);
        transcriptView.setLineSpacing(0f, 1.35f);
        transcriptView.setText("Waiting for PC recorder…\n\nTrigger recording from your Ubuntu PC (tray icon, Ctrl/Super hotkey, or web UI).");
        scrollView.addView(transcriptView, new ScrollView.LayoutParams(
                ScrollView.LayoutParams.MATCH_PARENT, ScrollView.LayoutParams.WRAP_CONTENT));

        root.addView(scrollView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1.0f));

        setContentView(root);

        running = true;
        mainHandler.postDelayed(tickRunnable, 1000L);
        startStreamLoop();
    }

    @Override
    protected void onDestroy() {
        running = false;
        mainHandler.removeCallbacks(tickRunnable);
        HttpURLConnection conn = activeConn;
        if (conn != null) {
            try {
                conn.disconnect();
            } catch (Throwable ignored) {
            }
        }
        if (streamThread != null) {
            streamThread.interrupt();
        }
        super.onDestroy();
    }

    private void startStreamLoop() {
        streamThread = new Thread(() -> {
            while (running) {
                HttpURLConnection conn = null;
                BufferedReader reader = null;
                try {
                    URL url = new URL(EVENTS_URL);
                    conn = (HttpURLConnection) url.openConnection();
                    conn.setConnectTimeout(4000);
                    conn.setReadTimeout(35000);
                    conn.setRequestProperty("Accept", "text/event-stream");
                    activeConn = conn;
                    conn.connect();

                    int code = conn.getResponseCode();
                    if (code != 200) {
                        postOffline("PC HTTP " + code + " — retrying…");
                        sleepQuietly(2000L);
                        continue;
                    }

                    reader = new BufferedReader(
                            new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8));
                    String line;
                    while (running && (line = reader.readLine()) != null) {
                        if (!line.startsWith("data:")) {
                            continue;
                        }
                        String payload = line.substring(5).trim();
                        if (payload.isEmpty()) {
                            continue;
                        }
                        final JSONObject obj = new JSONObject(payload);
                        mainHandler.post(() -> applySnapshot(obj));
                    }
                } catch (Exception e) {
                    if (running) {
                        Log.w(TAG, "stream disconnected: " + e.getMessage());
                        postOffline("Connect USB & run tinyasr-note serve on PC");
                    }
                } finally {
                    activeConn = null;
                    if (reader != null) {
                        try {
                            reader.close();
                        } catch (Throwable ignored) {
                        }
                    }
                    if (conn != null) {
                        try {
                            conn.disconnect();
                        } catch (Throwable ignored) {
                        }
                    }
                }
                if (running) {
                    sleepQuietly(2000L);
                }
            }
        }, "TinyASR-SSE");
        streamThread.start();
    }

    private void postOffline(final String reason) {
        mainHandler.post(() -> {
            if (!running) {
                return;
            }
            currentState = "offline";
            lastMeta = reason;
            updateBadge();
            metaView.setText(lastMeta);
        });
    }

    private void applySnapshot(JSONObject obj) {
        if (!running) {
            return;
        }
        currentState = obj.optString("state", "idle");
        baseElapsedSec = obj.optDouble("elapsed_sec", 0.0);
        stateReceivedAtMs = SystemClock.elapsedRealtime();

        String title = obj.optString("title", "");
        String lang = obj.optString("lang", "");
        if (lang.isEmpty()) {
            lang = obj.optString("requested_lang", "auto");
        }
        String mode = obj.optString("audio_mode", "desktop_and_mic");
        long rssKb = obj.optLong("worker_rss_kb", 0L);
        String workerText = rssKb > 0
                ? String.format(Locale.US, "%.1f MB", rssKb / 1024.0)
                : "standby";
        String modeLabel = "desktop_and_mic".equals(mode) ? "Desktop + Mic"
                : "desktop_only".equals(mode) ? "Desktop Only" : "Mic Only";

        String err = obj.optString("last_error", "");
        lastTitle = title;
        lastMeta = String.format(Locale.US, "Lang: %s · Worker: %s · %s", lang, workerText, modeLabel);
        if (!err.isEmpty()) {
            lastMeta += "\nError: " + err;
        }

        lastTranscript = obj.optString("transcript", "");
        lastPartial = obj.optString("partial", "");

        titleView.setText(lastTitle);
        metaView.setText(lastMeta);
        updateBadge();
        renderTranscript();
    }

    private void updateBadge() {
        if ("recording".equals(currentState)) {
            double extra = stateReceivedAtMs > 0
                    ? (SystemClock.elapsedRealtime() - stateReceivedAtMs) / 1000.0
                    : 0.0;
            badgeBg.setColor(COLOR_REC);
            badgeView.setText("● REC " + formatTime(baseElapsedSec + extra));
        } else if ("finalizing".equals(currentState)) {
            badgeBg.setColor(COLOR_FIN);
            badgeView.setText("SAVING…");
        } else if ("idle".equals(currentState)) {
            badgeBg.setColor(COLOR_IDLE);
            badgeView.setText("IDLE");
        } else if ("offline".equals(currentState)) {
            badgeBg.setColor(COLOR_OFFLINE);
            badgeView.setText("OFFLINE");
        } else {
            badgeBg.setColor(COLOR_OFFLINE);
            badgeView.setText("CONNECTING");
        }
    }

    private void renderTranscript() {
        if (lastTranscript.isEmpty() && lastPartial.isEmpty()) {
            transcriptView.setTextColor(COLOR_MUTED);
            if ("recording".equals(currentState)) {
                transcriptView.setText("Listening…");
            } else {
                transcriptView.setText("Waiting for PC recorder…\n\nTrigger recording from your Ubuntu PC (tray icon, hotkey, or web UI).");
            }
            return;
        }

        boolean stickToBottom = isNearBottom();
        SpannableStringBuilder sb = new SpannableStringBuilder();
        if (!lastTranscript.isEmpty()) {
            sb.append(lastTranscript);
            sb.setSpan(new ForegroundColorSpan(COLOR_TEXT), 0, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        }
        if (!lastPartial.isEmpty()) {
            if (sb.length() > 0) {
                sb.append(" ");
            }
            int start = sb.length();
            sb.append(lastPartial);
            sb.setSpan(new ForegroundColorSpan(COLOR_MUTED), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        }
        transcriptView.setText(sb);

        if (stickToBottom) {
            scrollView.post(() -> scrollView.fullScroll(View.FOCUS_DOWN));
        }
    }

    private boolean isNearBottom() {
        if (scrollView.getChildCount() == 0) {
            return true;
        }
        View child = scrollView.getChildAt(0);
        int diff = child.getBottom() - (scrollView.getHeight() + scrollView.getScrollY());
        return diff <= dp(120);
    }

    private static String formatTime(double sec) {
        long total = Math.max(0L, (long) sec);
        long h = total / 3600L;
        long m = (total % 3600L) / 60L;
        long s = total % 60L;
        if (h > 0) {
            return String.format(Locale.US, "%02d:%02d:%02d", h, m, s);
        }
        return String.format(Locale.US, "%02d:%02d", m, s);
    }

    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }

    private static void sleepQuietly(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException ignored) {
        }
    }
}
