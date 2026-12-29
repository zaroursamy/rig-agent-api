// Fixed-token replay. Keep the final prompt projection in prefill on both engines.
#include <llama.h>
#include <stdio.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    llama_token ids[160];
    if (argc != 2) return 1;
    for (int i = 0; i < 160; i++)
        if (scanf("%d", &ids[i]) != 1) return 1;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    for (int run = 0; run <= 3; run++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        double start = now();
        if (llama_decode(ctx, llama_batch_get_one(ids, 128))) return 4;
        llama_synchronize(ctx);
        double mid = now();
        for (int i = 128; i < 160; i++) {
            if (llama_decode(ctx, llama_batch_get_one(ids + i, 1))) return 5;
            llama_synchronize(ctx);
        }
        if (run) printf("%.6f %.6f\n", mid - start, now() - mid);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
