// Node-API adapter for TinyASR's native C interface. One state per recognizer.
// The model outlives its active file and can be reused across a directory.
#include <node_api.h>
#include <stdlib.h>
#include "tinylid.h"
#include "tinyasr.h"

typedef struct {
    TinylidModel *lid;
    tinyasr_models *model;
    tinyasr_file *file;
    uint32_t threads;
} State;

static const napi_type_tag state_tag = {0xa08a69a185dd8ee7ULL, 0x806ad3b86047812dULL};

static void destroy(napi_env env, void *data, void *hint) {
    (void)env;
    (void)hint;
    State *s = data;
    tinyasr_file_free(s->file);
    tinyasr_free(s->model);
    tinylid_free(s->lid);
    free(s);
}

static napi_value error(napi_env env, const char *msg) {
    napi_throw_error(env, NULL, msg);
    return NULL;
}

static int buffer(napi_env env, napi_value arg, void **ptr, size_t *size) {
    bool ok;
    return napi_is_buffer(env, arg, &ok) == napi_ok && ok &&
        napi_get_buffer_info(env, arg, ptr, size) == napi_ok && *size;
}

// Validate the receiver on every call, including after a failed load.
#define ARGS(n) \
    napi_value self, a[(n)+1]; size_t argc = (n)+1; State *s; bool valid; \
    if (napi_get_cb_info(env, info, &argc, a, &self, NULL) != napi_ok || argc != (n) || \
        napi_check_object_type_tag(env, self, &state_tag, &valid) != napi_ok || !valid || \
        napi_unwrap(env, self, (void **)&s) != napi_ok) \
        return error(env, "Invalid TinyASR call")

static napi_value detect(napi_env env, napi_callback_info info) {
    ARGS(2);
    void *pcm, *langs;
    size_t size, len;
    char lang[32];
    float probability = 0;
    if (!buffer(env, a[0], &pcm, &size) || size%4 || (uintptr_t)pcm%_Alignof(float) ||
        !buffer(env, a[1], &langs, &len) || ((char *)langs)[len-1] ||
        tinylid_detect(s->lid, pcm, size/4, langs, lang, sizeof lang, &probability) < 0)
        return error(env, "Language detection failed");
    napi_value out, language, score;
    napi_create_object(env, &out);
    napi_create_string_utf8(env, lang, NAPI_AUTO_LENGTH, &language);
    napi_create_double(env, probability, &score);
    napi_set_named_property(env, out, "language", language);
    napi_set_named_property(env, out, "probability", score);
    return out;
}

static napi_value load(napi_env env, napi_callback_info info) {
    ARGS(3);
    void *asr, *vad, *para;
    size_t na, nv, np;
    char msg[512] = {0};
    if (s->file || !buffer(env, a[0], &asr, &na) || !buffer(env, a[1], &vad, &nv) ||
        !buffer(env, a[2], &para, &np))
        return error(env, "Invalid TinyASR model arguments");
    tinyasr_free(s->model);
    s->model = tinyasr_load(asr, na, vad, nv, msg, sizeof msg);
    if (!s->model || !tinyasr_set_para(s->model, para, np, msg, sizeof msg))
        return error(env, msg);
    tinyasr_set_threads(s->model, s->threads);
    return NULL;
}

static napi_value start(napi_env env, napi_callback_info info) {
    ARGS(2);
    char lang[32], msg[512] = {0};
    uint32_t beam;
    if (s->file || !s->model ||
        napi_get_value_string_utf8(env, a[0], lang, sizeof lang, NULL) != napi_ok ||
        napi_get_value_uint32(env, a[1], &beam) != napi_ok)
        return error(env, "Invalid TinyASR start arguments");
    s->file = tinyasr_file_new(s->model, lang, beam, msg, sizeof msg);
    return s->file ? NULL : error(env, msg);
}

static napi_value push(napi_env env, napi_callback_info info) {
    ARGS(1);
    void *pcm;
    size_t size;
    if (!s->file || !buffer(env, a[0], &pcm, &size) || size%4 || (uintptr_t)pcm%_Alignof(float))
        return error(env, "Invalid TinyASR audio");
    tinyasr_file_push(s->file, pcm, size/4);
    return NULL;
}

static napi_value next(napi_env env, napi_callback_info info) {
    ARGS(0);
    const char *json = tinyasr_file_next(s->file);
    if (!json) return NULL;
    napi_value out;
    napi_create_string_utf8(env, json, NAPI_AUTO_LENGTH, &out);
    return out;
}

static napi_value position(napi_env env, napi_callback_info info) {
    ARGS(0);
    napi_value out;
    napi_create_double(env, tinyasr_file_position(s->file), &out);
    return out;
}

static napi_value finish(napi_env env, napi_callback_info info) {
    ARGS(0);
    tinyasr_file_finish(s->file);
    return NULL;
}

static napi_value close_file(napi_env env, napi_callback_info info) {
    ARGS(0);
    tinyasr_file_free(s->file);
    s->file = NULL;
    return NULL;
}

static napi_value create(napi_env env, napi_callback_info info) {
    napi_value a[3], obj;
    size_t argc = 3, nl, nv;
    void *lid, *vad;
    uint32_t threads;
    if (napi_get_cb_info(env, info, &argc, a, NULL, NULL) != napi_ok || argc != 3 ||
        !buffer(env, a[0], &lid, &nl) || !buffer(env, a[1], &vad, &nv) ||
        napi_get_value_uint32(env, a[2], &threads) != napi_ok || !threads || threads > 128)
        return error(env, "Invalid TinyASR configuration");
    State *s = calloc(1, sizeof *s);
    if (!s) return error(env, "Out of memory");
    s->lid = tinylid_load(lid, nl);
    if (!s->lid || tinylid_set_vad(s->lid, vad, nv)) {
        destroy(env, s, NULL);
        return error(env, "Cannot load language detector");
    }
    s->threads = threads;
    tinylid_set_threads(s->lid, threads);
    if (napi_create_object(env, &obj) != napi_ok ||
        napi_type_tag_object(env, obj, &state_tag) != napi_ok ||
        napi_wrap(env, obj, s, destroy, NULL, NULL) != napi_ok) {
        destroy(env, s, NULL);
        return error(env, "Cannot initialize TinyASR");
    }
#define METHOD(name, fn) { .utf8name = name, .method = fn }
    const napi_property_descriptor props[] = {
        METHOD("detect", detect), METHOD("load", load), METHOD("start", start),
        METHOD("push", push), METHOD("next", next), METHOD("position", position),
        METHOD("finish", finish), METHOD("close", close_file)
    };
    napi_define_properties(env, obj, sizeof props/sizeof *props, props);
    return obj;
}

NAPI_MODULE_INIT() {
    (void)exports;
    napi_value fn;
    napi_create_function(env, "create", NAPI_AUTO_LENGTH, create, NULL, &fn);
    return fn;
}
