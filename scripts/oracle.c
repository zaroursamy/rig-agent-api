// Standalone development oracle only. Link against llama.cpp v1.1.1.
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc < 2) return 1;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = argc == 2;
    mp.n_gpu_layers = 999;
    struct llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 2;
    const struct llama_vocab *v = llama_model_get_vocab(m);
    if (mp.vocab_only) {
        char buf[65536];
        llama_token ids[65536];
        int n = llama_tokenize(v, buf, fread(buf,1,sizeof buf,stdin), ids,65536,false,true);
        if(n <= 0) return 3;
        for(int i=0;i<n;i++) printf("%d\n",ids[i]);
    } else {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 128;
        struct llama_context *ctx = llama_init_from_model(m,cp);
        if (!ctx) return 4;
        for(int i=2;i<argc;i++) {
            llama_token t = atoi(argv[i]);
            if (llama_decode(ctx,llama_batch_get_one(&t,1))) return 5;
            if (fwrite(llama_get_logits_ith(ctx,-1),sizeof(float),llama_vocab_n_tokens(v),stdout)!=248320) return 6;
        }
        llama_free(ctx);
    }
    llama_model_free(m);
    llama_backend_free();
}
