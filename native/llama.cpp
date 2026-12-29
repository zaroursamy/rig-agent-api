#include "server-context.h"
#include "fit.h"
#include "log.h"

#include <mutex>
#include <stdexcept>
#include <thread>

namespace {
struct engine {
    common_params params;
    server_context context;
    server_routes routes{params, context};
    std::thread worker;

    engine(const char * path, int32_t context_size, int32_t gpu_layers) {
        params.model.path = path;
        params.n_ctx = context_size;
        params.n_gpu_layers = gpu_layers;
        params.n_parallel = 1;
        postprocess_cpu_params(params.cpuparams);
        postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);

        if (!context.load_model(params)) {
            throw std::runtime_error("impossible de charger le modèle GGUF (voir les logs llama.cpp)");
        }

        size_t gpu_model_bytes = 0;
        for (const auto & row : common_memory_breakdown_rows(context.get_llama_context())) {
            if (row.kind == common_memory_breakdown_row::DEVICE) {
                gpu_model_bytes += row.model;
            }
        }
        if (gpu_model_bytes == 0) {
            throw std::runtime_error("aucun poids du modèle transféré sur Metal");
        }
        LOG_INF("Metal: %zu MiB de poids du modèle sur le GPU\n", gpu_model_bytes / (1024 * 1024));

        routes.update_meta(context);
        // Wait for one task before publishing the engine. A drop immediately
        // after startup must not race with start_loop setting the queue running.
        auto ready = context.get_response_reader();
        server_task task(SERVER_TASK_TYPE_METRICS);
        task.id = ready.get_new_id();
        ready.post_task(std::move(task));
        worker = std::thread([this] { context.start_loop(); });
        ready.next([] { return false; });
    }

    ~engine() {
        if (worker.joinable()) {
            context.terminate();
            worker.join();
        }
    }
};

struct result {
    int status;
    std::string body;
};
}

extern "C" engine * rig_llama_load(
    const char * path, int32_t context_size, int32_t gpu_layers, result ** error
) {
    try {
        static std::once_flag initialized;
        std::call_once(initialized, [] {
            common_init();
            llama_backend_init();
        });

        if (!llama_supports_gpu_offload()) {
            throw std::runtime_error("aucun GPU compatible Metal disponible");
        }
        return new engine(path, context_size, gpu_layers);
    } catch (const std::exception & exception) {
        *error = new result{500, exception.what()};
        return nullptr;
    }
}

extern "C" void rig_llama_free(engine * model) {
    delete model;
}

extern "C" result * rig_llama_complete(engine * model, const char * body, size_t length) {
    try {
        const std::function<bool()> should_stop = [] { return false; };
        const server_http_req request{{}, {}, {}, {}, std::string(body, length), {}, should_stop};
        auto response = model->routes.post_chat_completions(request);
        response->on_complete();
        return new result{response->status, std::move(response->data)};
    } catch (const std::exception & exception) {
        return new result{500, json{{"error", {{"message", exception.what()}}}}.dump()};
    }
}

extern "C" int rig_llama_result_status(const result * response) {
    return response->status;
}

extern "C" const char * rig_llama_result_data(const result * response, size_t * length) {
    *length = response->body.size();
    return response->body.data();
}

extern "C" void rig_llama_result_free(result * response) {
    delete response;
}
