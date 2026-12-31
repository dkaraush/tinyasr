#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tinyasr.h"
#include "tinylid.h"

/* Non-removable check macro so tests remain active even with -DNDEBUG. */
#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);             \
            abort();                                                                    \
        }                                                                               \
    } while (0)

static int g_par_calls = 0;

static void host_parallel_for(void *user, size_t n, tinyasr_task task, void *ctx) {
    int *counter = (int *)user;
    if (counter) {
        *counter += 1;
    }
    for (size_t i = 0; i < n; ++i) {
        task(ctx, i);
    }
}

static double dummy_clock(void) {
    return 1.25;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz <= 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t nread = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (nread != (size_t)sz) {
        free(buf);
        return NULL;
    }
    *out_len = (size_t)sz;
    return buf;
}

static void test_null_and_invalid_inputs(void) {
    char err[256];
    uint8_t garbage[16] = {1, 2, 3, 4, 5, 6, 7, 8};
    float pcm[16] = {0};
    float out[16] = {0};
    char lang[32];
    float prob = -1.0f;

    /* Version & clean last_error state */
    uint32_t ver = tinyasr_version();
    CHECK(ver >= 10);
    CHECK(tinyasr_last_error() == NULL);

    /* tinyasr_load: NULL pointers, corrupt bytes, and negative-cast (size_t)-1 length */
    memset(err, 0, sizeof(err));
    CHECK(tinyasr_load(NULL, 0, NULL, 0, err, sizeof(err)) == NULL);
    CHECK(err[0] != '\0');
    const char *e1 = tinyasr_last_error();
    CHECK(e1 != NULL && e1[0] != '\0');
    /* Reading tinyasr_last_error() repeatedly must keep returning the error. */
    CHECK(tinyasr_last_error() != NULL);
    /* Subsequent clean call clears tinyasr_last_error(). */
    CHECK(tinyasr_version() == ver);
    CHECK(tinyasr_last_error() == NULL);

    memset(err, 0, sizeof(err));
    CHECK(tinyasr_load(garbage, (size_t)-1, garbage, sizeof(garbage), err, sizeof(err)) == NULL);
    CHECK(err[0] != '\0');
    CHECK(tinyasr_last_error() != NULL);

    memset(err, 0, sizeof(err));
    CHECK(tinyasr_load(garbage, sizeof(garbage), garbage, sizeof(garbage), err, sizeof(err)) == NULL);
    CHECK(err[0] != '\0');

    /* tinyasr_load_file: NULL and nonexistent paths */
    memset(err, 0, sizeof(err));
    CHECK(tinyasr_load_file(NULL, NULL, err, sizeof(err)) == NULL);
    CHECK(err[0] != '\0');

    memset(err, 0, sizeof(err));
    CHECK(tinyasr_load_file("/nonexistent/model.tzf", "/nonexistent/vad.onnx", err, sizeof(err)) == NULL);
    CHECK(err[0] != '\0');

    /* tinyasr_models NULL object safety */
    CHECK(tinyasr_set_para(NULL, NULL, 0, err, sizeof(err)) == 0);
    CHECK(tinyasr_set_para(NULL, garbage, (size_t)-1, NULL, 0) == 0);
    CHECK(tinyasr_set_para_file(NULL, NULL, err, sizeof(err)) == 0);
    CHECK(tinyasr_chunk_ms(NULL) == 0);
    CHECK(tinyasr_lang_count(NULL) == 0);
    CHECK(tinyasr_lang(NULL, 0) == NULL);
    tinyasr_set_threads(NULL, 2);
    tinyasr_set_parallel_for(NULL, NULL, NULL, 2);
    tinyasr_free(NULL);

    /* tinyasr_session NULL object safety */
    memset(err, 0, sizeof(err));
    CHECK(tinyasr_session_new(NULL, "en", NULL, 0, 0, err, sizeof(err)) == NULL);
    CHECK(err[0] != '\0');
    CHECK(tinyasr_session_push(NULL, NULL, 0) == NULL);
    CHECK(tinyasr_session_push(NULL, pcm, (size_t)-1) == NULL);
    CHECK(tinyasr_session_finish(NULL) == NULL);
    CHECK(tinyasr_session_lang(NULL) == NULL);
    tinyasr_session_set_context(NULL, "title", "desc", "cap", 1.5f);
    tinyasr_session_free(NULL);

    /* tinyasr_file NULL object safety */
    memset(err, 0, sizeof(err));
    CHECK(tinyasr_file_new(NULL, "en", 0, err, sizeof(err)) == NULL);
    CHECK(err[0] != '\0');
    tinyasr_file_set_context(NULL, NULL, NULL, NULL, 0.0f);
    tinyasr_file_push(NULL, NULL, 0);
    tinyasr_file_push(NULL, pcm, (size_t)-1);
    tinyasr_file_finish(NULL);
    CHECK(tinyasr_file_lang(NULL) == NULL);
    CHECK(tinyasr_file_next(NULL) == NULL);
    CHECK(tinyasr_file_progress(NULL) < 0.0f);
    CHECK(tinyasr_file_position(NULL) < 0.0f);
    tinyasr_file_free(NULL);

    /* tinylid NULL & invalid input safety */
    CHECK(tinylid_load(NULL, 0) == NULL);
    CHECK(tinyasr_last_error() != NULL);
    CHECK(tinylid_load(garbage, (size_t)-1) == NULL);
    CHECK(tinylid_load(garbage, sizeof(garbage)) == NULL);
    CHECK(tinylid_num_languages(NULL) == 0);
    CHECK(tinylid_language(NULL, 0) == NULL);
    tinylid_set_threads(NULL, 2);
    tinylid_set_parallel_for(NULL, NULL, NULL, 2);
    CHECK(tinylid_set_vad(NULL, NULL, 0) == -1);
    CHECK(tinylid_set_vad(NULL, garbage, (size_t)-1) == -1);
    CHECK(tinylid_speech(NULL, pcm, 16, out) == -1);
    CHECK(tinylid_predict(NULL, pcm, 16, 16000, 0, out) == -1);
    CHECK(tinylid_predict_parallel(NULL, pcm, 16, 16000, 0, out) == -1);
    CHECK(tinylid_restrict(NULL, pcm, "en,ru", out) == -1);
    memset(lang, 'X', sizeof(lang));
    CHECK(tinylid_detect(NULL, pcm, 16, "en,ru", lang, sizeof(lang), &prob) == -1);
    CHECK(lang[0] == '\0');
    CHECK(tinylid_detect(NULL, pcm, 16, "en,ru", NULL, 0, NULL) == -1);
    CHECK(tinylid_log_mel(NULL, pcm, 16, 16000, out) == -1);
    tinylid_free(NULL);

    printf("PASS: NULL and invalid-argument safety tests\n");
}

static void test_with_models_if_available(void) {
    const char *dir = getenv("TINYASR_MODELS_DIR");
    if (!dir || dir[0] == '\0') {
        printf("SKIP: real-model smoke test (set TINYASR_MODELS_DIR to enable)\n");
        return;
    }

    char asr_path[1024];
    char vad_path[1024];
    char lid_path[1024];
    char para_path[1024];
    int n1 = snprintf(asr_path, sizeof(asr_path), "%s/en-ru-uk.tzf", dir);
    int n2 = snprintf(vad_path, sizeof(vad_path), "%s/silero_vad.onnx", dir);
    int n3 = snprintf(lid_path, sizeof(lid_path), "%s/tinylid.bin", dir);
    int n4 = snprintf(para_path, sizeof(para_path), "%s/tinypar.tpar", dir);
    if (n1 <= 0 || n2 <= 0 || n3 <= 0 || n4 <= 0 ||
        (size_t)n1 >= sizeof(asr_path) || (size_t)n2 >= sizeof(vad_path) ||
        (size_t)n3 >= sizeof(lid_path) || (size_t)n4 >= sizeof(para_path)) {
        printf("SKIP: TINYASR_MODELS_DIR path too long\n");
        return;
    }

    FILE *check_asr = fopen(asr_path, "rb");
    FILE *check_vad = fopen(vad_path, "rb");
    if (!check_asr || !check_vad) {
        if (check_asr) fclose(check_asr);
        if (check_vad) fclose(check_vad);
        printf("SKIP: required models (en-ru-uk.tzf, silero_vad.onnx) not found in %s\n", dir);
        return;
    }
    fclose(check_asr);
    fclose(check_vad);

    char err[512];
    memset(err, 0, sizeof(err));
    tinyasr_models *m = tinyasr_load_file(asr_path, vad_path, err, sizeof(err));
    CHECK(m != NULL);
    CHECK(tinyasr_chunk_ms(m) > 0);
    uint32_t nlangs = tinyasr_lang_count(m);
    CHECK(nlangs >= 1);
    const char *first_lang = tinyasr_lang(m, 0);
    CHECK(first_lang != NULL && first_lang[0] != '\0');
    CHECK(tinyasr_lang(m, nlangs + 10) == NULL);

    /* Optional tinypar */
    FILE *check_para = fopen(para_path, "rb");
    if (check_para) {
        fclose(check_para);
        int rc_para = tinyasr_set_para_file(m, para_path, err, sizeof(err));
        CHECK(rc_para == 1);
        rc_para = tinyasr_set_para(m, NULL, 0, err, sizeof(err));
        CHECK(rc_para == 1);
    }

    /* Invalid para args must fail cleanly */
    uint8_t dummy = 0;
    CHECK(tinyasr_set_para(m, NULL, 10, err, sizeof(err)) == 0);
    CHECK(tinyasr_last_error() != NULL);
    CHECK(tinyasr_set_para(m, &dummy, (size_t)-1, err, sizeof(err)) == 0);
    CHECK(tinyasr_last_error() != NULL);

    /* Invalid languages rejected cleanly */
    CHECK(tinyasr_session_new(m, NULL, NULL, 0, 0, err, sizeof(err)) == NULL);
    CHECK(tinyasr_session_new(m, "", NULL, 0, 0, err, sizeof(err)) == NULL);
    CHECK(tinyasr_session_new(m, "en,ru", NULL, 0, 0, err, sizeof(err)) == NULL);
    CHECK(tinyasr_session_new(m, "zz-invalid", NULL, 0, 0, err, sizeof(err)) == NULL);

    /* Test in-memory tinyasr_load as well */
    size_t asr_len = 0, vad_len_mem = 0;
    uint8_t *asr_buf = read_entire_file(asr_path, &asr_len);
    uint8_t *vad_buf_mem = read_entire_file(vad_path, &vad_len_mem);
    CHECK(asr_buf != NULL && vad_buf_mem != NULL);
    tinyasr_models *m_mem = tinyasr_load(asr_buf, asr_len, vad_buf_mem, vad_len_mem, err, sizeof(err));
    free(asr_buf);
    free(vad_buf_mem);
    CHECK(m_mem != NULL);
    CHECK(tinyasr_lang_count(m_mem) == nlangs);
    tinyasr_free(m_mem);

    /* Exercise set_threads and custom host parallel_for trampoline */
    tinyasr_set_threads(m, 2);
    g_par_calls = 0;
    tinyasr_set_parallel_for(m, host_parallel_for, &g_par_calls, 2);

    const size_t nsamples = 16000;
    float *pcm = (float *)calloc(nsamples, sizeof(float));
    CHECK(pcm != NULL);

    /* Live session smoke test (with custom clock callback) */
    tinyasr_session *s = tinyasr_session_new(m, first_lang, dummy_clock, 1, 1, err, sizeof(err));
    CHECK(s != NULL);
    CHECK(tinyasr_session_lang(s) != NULL);
    tinyasr_session_set_context(s, "Test", NULL, NULL, 0.0f);
    CHECK(tinyasr_session_push(s, pcm, (size_t)-1) == NULL);
    CHECK(tinyasr_last_error() != NULL);
    CHECK(tinyasr_session_push(s, NULL, 10) == NULL);
    CHECK(tinyasr_last_error() != NULL);
    const char *ev_push = tinyasr_session_push(s, pcm, nsamples);
    CHECK(ev_push != NULL && ev_push[0] == '[');
    const char *ev_fin = tinyasr_session_finish(s);
    CHECK(ev_fin != NULL && ev_fin[0] == '[');
    tinyasr_session_free(s);

    /* File transcription smoke test */
    tinyasr_file *f = tinyasr_file_new(m, first_lang, 1, err, sizeof(err));
    CHECK(f != NULL);
    CHECK(tinyasr_file_lang(f) != NULL);
    tinyasr_file_set_context(f, NULL, NULL, NULL, 0.0f);
    tinyasr_file_push(f, NULL, 10);
    CHECK(tinyasr_last_error() != NULL);
    tinyasr_file_push(f, pcm, nsamples);
    tinyasr_file_finish(f);
    while (tinyasr_file_next(f) != NULL) {
    }
    CHECK(tinyasr_file_progress(f) >= 0.0f);
    CHECK(tinyasr_file_position(f) >= 0.0f);
    tinyasr_file_free(f);
    tinyasr_set_parallel_for(m, NULL, NULL, 1);
    tinyasr_free(m);

    /* tinylid smoke test if tinylid.bin is present */
    size_t lid_len = 0;
    uint8_t *lid_buf = read_entire_file(lid_path, &lid_len);
    if (lid_buf) {
        TinylidModel *lid = tinylid_load(lid_buf, lid_len);
        free(lid_buf);
        CHECK(lid != NULL);

        uint32_t lid_langs = tinylid_num_languages(lid);
        CHECK(lid_langs > 0);
        CHECK(tinylid_language(lid, 0) != NULL);
        CHECK(tinylid_language(lid, lid_langs + 10) == NULL);

        size_t vad_len = 0;
        uint8_t *vad_buf = read_entire_file(vad_path, &vad_len);
        CHECK(vad_buf != NULL);
        int rc_vad = tinylid_set_vad(lid, vad_buf, vad_len);
        free(vad_buf);
        CHECK(rc_vad == 0);

        /* Exact and partial overlapping audio/out buffers must be rejected cleanly */
        CHECK(tinylid_speech(lid, pcm, 512, pcm) == -1);
        CHECK(tinyasr_last_error() != NULL);
        CHECK(tinylid_speech(lid, pcm, 512, pcm + 10) == -1);
        CHECK(tinyasr_last_error() != NULL);

        /* Valid speech extraction on silence returns 0 samples */
        float *speech_out = (float *)calloc(nsamples, sizeof(float));
        CHECK(speech_out != NULL);
        int64_t nspeech = tinylid_speech(lid, pcm, nsamples, speech_out);
        CHECK(nspeech >= 0 && (size_t)nspeech <= nsamples);
        free(speech_out);

        /* Predict + restrict + parallel_for trampoline */
        float *probs = (float *)calloc(lid_langs, sizeof(float));
        CHECK(probs != NULL);
        CHECK(tinylid_predict(lid, pcm, nsamples, 16000, 0, probs) == 0);
        CHECK(tinylid_predict(lid, pcm, nsamples, 0, 0, probs) == -1);
        CHECK(tinylid_predict(lid, pcm, nsamples, 999999, 0, probs) == -1);

        int lid_par_calls = 0;
        tinylid_set_parallel_for(lid, host_parallel_for, &lid_par_calls, 2);
        CHECK(tinylid_predict_parallel(lid, pcm, nsamples, 16000, 0, probs) == 0);
        CHECK(lid_par_calls > 0);
        tinylid_set_parallel_for(lid, NULL, NULL, 1);

        CHECK(tinylid_restrict(lid, probs, "en,ru,uk", probs) == 0);
        free(probs);

        /* log-mel on live model */
        const size_t mel_len = 80u * 3000u;
        float *mel = (float *)calloc(mel_len, sizeof(float));
        CHECK(mel != NULL);
        CHECK(tinylid_log_mel(lid, pcm, nsamples, 16000, mel) == 0);
        free(mel);

        /* Detect on silence */
        char detected[32];
        float p_det = -1.0f;
        int32_t det_rc = tinylid_detect(lid, pcm, nsamples, "en,ru,uk", detected, sizeof(detected), &p_det);
        CHECK(det_rc == 0 || det_rc == 1);

        /* In-place output buffer reuse (output == input) must be UB-free */
        CHECK(nsamples >= (size_t)lid_langs);
        CHECK(tinylid_predict(lid, pcm, nsamples, 16000, 0, pcm) == 0);

        tinylid_free(lid);
    }

    free(pcm);
    printf("PASS: real-model ASR + VAD + LID smoke test (%s)\n", dir);
}

int main(void) {
    test_null_and_invalid_inputs();
    test_with_models_if_available();
    return 0;
}
