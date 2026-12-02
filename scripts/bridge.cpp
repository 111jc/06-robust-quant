#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct Model {
    llama_model * weights = nullptr;
    llama_context * ctx = nullptr;
    llama_batch batch{};
    std::string capture;
    bool stop_after_capture = false;
    std::vector<float> hidden;
    ~Model() {
        if (batch.token) llama_batch_free(batch);
        if (ctx) llama_free(ctx);
        if (weights) llama_model_free(weights);
    }
};
static bool tap(ggml_tensor * tensor, bool ask, void * state) {
    auto & model = *static_cast<Model *>(state);
    if (model.capture != ggml_get_name(tensor)) return false;
    if (ask) return true;
    if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) return false;
    model.hidden.resize(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, model.hidden.data(), 0, ggml_nbytes(tensor));
    return !model.stop_after_capture;
}
static void log_warnings(ggml_log_level level, const char * msg, void *) {
    if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) std::fputs(msg, stderr);
}
#define EXPORT extern "C" __declspec(dllexport)
EXPORT void init(const char * bin) {
    llama_log_set(log_warnings, nullptr);
    ggml_backend_load_all_from_path(bin);
    llama_backend_init();
}
EXPORT Model * open_model(const char * path, int threads, int ctx_size, int batch_size, int layer, int capture_only) {
    auto m = std::make_unique<Model>();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    m->weights = llama_model_load_from_file(path, mp);
    if (!m->weights) return nullptr;
    auto cp = llama_context_default_params();
    cp.n_ctx = ctx_size; cp.n_batch = batch_size; cp.n_ubatch = batch_size;
    cp.n_threads = threads; cp.n_threads_batch = threads;
    cp.n_seq_max = 1; cp.offload_kqv = false; cp.op_offload = false;
    if (layer >= 0) {
        m->stop_after_capture = capture_only != 0;
        m->capture = "l_out-" + std::to_string(layer);
        cp.cb_eval = tap; cp.cb_eval_user_data = m.get();
    }
    m->ctx = llama_init_from_model(m->weights, cp);
    if (!m->ctx) return nullptr;
    m->batch = llama_batch_init(batch_size, 0, 1);
    return m.release();
}
EXPORT void close_model(Model * m) { delete m; }
EXPORT int vocab(Model * m) { return llama_vocab_n_tokens(llama_model_get_vocab(m->weights)); }
EXPORT int tokenize(Model * m, const char * data, int size, int * out, int cap) {
    return llama_tokenize(llama_model_get_vocab(m->weights), data, size, out, cap, false, false);
}
EXPORT int piece(Model * m, int id, char * buf, int cap) {
    return llama_token_to_piece(llama_model_get_vocab(m->weights), id, buf, cap, 0, false);
}
EXPORT int forward(Model * m, const int * tokens, int n, int start, int all) {
    if (n < 1 || n > static_cast<int>(llama_n_batch(m->ctx))) return -98;
    if (!start) llama_memory_clear(llama_get_memory(m->ctx), true);
    m->hidden.clear();
    m->batch.n_tokens = n;
    for (int i=0; i<n; ++i) {
        m->batch.token[i] = tokens[i]; m->batch.pos[i] = start+i;
        m->batch.n_seq_id[i] = 1; m->batch.seq_id[i][0] = 0;
        m->batch.logits[i] = all || (i == n-1);
    }
    int status = llama_decode(m->ctx, m->batch);
    llama_synchronize(m->ctx);
    return status;
}
EXPORT const float * logits(Model * m) { return llama_get_logits(m->ctx); }
EXPORT const float * hidden(Model * m, int * count) {
    *count = static_cast<int>(m->hidden.size());
    return m->hidden.data();
}
