#include "policy_value_network.h"

#include <ATen/Context.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/cuda.h>
#include <torch/csrc/jit/passes/freeze_module.h>
#include <torch/script.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

constexpr float kPolicySumTolerance = 1e-3f;

bool IsValidEvaluation(const Evaluation& evaluation) {
  float policy_sum = 0.f;
  for (float prob : evaluation.policy) {
    if (!std::isfinite(prob) || prob < 0.f) return false;
    policy_sum += prob;
  }

  return std::isfinite(policy_sum) &&
         std::abs(policy_sum - 1.f) <= kPolicySumTolerance &&
         std::isfinite(evaluation.value) && std::abs(evaluation.value) <= 1.f;
}

void EncodePositionsInto(const std::vector<GamePosition>& positions,
                         float* destination) {
  constexpr size_t kFeatureSize =
      static_cast<size_t>(PolicyValueNetwork::kChannels) * kActionCount;
  std::memset(destination, 0, positions.size() * kFeatureSize * sizeof(float));

  for (size_t i = 0; i < positions.size(); ++i) {
    float* row = destination + i * kFeatureSize;
    const GamePosition& position = positions[i];
    const Cell own_cell = ToCell(position.current_player());
    const Board& board = position.board();

    for (Action action = 0; action < kActionCount; ++action) {
      const Cell cell = board.GetCell(action);
      if (cell != Cell::kEmpty) {
        const int channel = (cell == own_cell)
                                ? PolicyValueNetwork::kOwnChannel
                                : PolicyValueNetwork::kOpponentChannel;
        row[channel * kActionCount + action] = 1.f;
      }
    }

    if (position.last_move().has_value()) {
      row[PolicyValueNetwork::kLastMoveChannel * kActionCount +
          *position.last_move()] = 1.f;
    }
  }
}

struct CudaGraphSlot {
  c10::cuda::CUDAStream stream;
  torch::Tensor host_input;     // Pinned FP32 [B, 3, 15, 15]
  torch::Tensor static_input;   // CUDA FP16   [B, 3, 15, 15]
  torch::Tensor static_policy;  // CUDA FP32   [B, 225]
  torch::Tensor static_value;   // CUDA FP32   [B, 1]
  torch::Tensor host_policy;    // Pinned FP32 [B, 225]
  torch::Tensor host_value;     // Pinned FP32 [B, 1]
  at::cuda::CUDAGraph graph;

  CudaGraphSlot(int64_t batch_size, torch::Device device)
      : stream(c10::cuda::getStreamFromPool()),
        host_input(torch::empty(
            {batch_size, PolicyValueNetwork::kChannels, kBoardSize, kBoardSize},
            torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true))),
        static_input(torch::empty(
            {batch_size, PolicyValueNetwork::kChannels, kBoardSize, kBoardSize},
            torch::TensorOptions().dtype(torch::kHalf).device(device))),
        static_policy(torch::empty(
            {batch_size, kActionCount},
            torch::TensorOptions().dtype(torch::kFloat32).device(device))),
        static_value(torch::empty(
            {batch_size, 1},
            torch::TensorOptions().dtype(torch::kFloat32).device(device))),
        host_policy(torch::empty(
            {batch_size, kActionCount},
            torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true))),
        host_value(torch::empty(
            {batch_size, 1},
            torch::TensorOptions()
                .dtype(torch::kFloat32)
                .pinned_memory(true))) {}
};

}  // namespace

struct PolicyValueNetwork::Impl {
  torch::jit::Module module;
  torch::Device device{torch::kCUDA};
  bool use_cuda_opt = false;
  std::unordered_map<int64_t, std::unique_ptr<CudaGraphSlot>> graph_slots;

  // CPU (or unoptimized) forward pass over [B,3,15,15] float32.
  c10::IValue ForwardCpu(const std::vector<GamePosition>& positions) {
    const int64_t batch_size = static_cast<int64_t>(positions.size());
    std::vector<float> features(positions.size() * kChannels * kActionCount);
    EncodePositionsInto(positions, features.data());

    const torch::Tensor input =
        torch::from_blob(features.data(),
                         {batch_size, kChannels, kBoardSize, kBoardSize},
                         torch::TensorOptions().dtype(torch::kFloat32))
            .to(device);
    return module.forward({input});
  }

  // Converts raw (log_policy, value) tensors into one Evaluation per row.
  static std::vector<Evaluation> ToEvaluations(const c10::IValue& output) {
    const auto& elements = output.toTuple()->elements();
    const torch::Tensor policy_cpu =
        elements[0].toTensor().exp().to(torch::kCPU).contiguous();
    const torch::Tensor value_cpu =
        elements[1].toTensor().to(torch::kCPU).contiguous();

    return CopyToEvaluations(policy_cpu, value_cpu);
  }

  static std::vector<Evaluation> CopyToEvaluations(
      const torch::Tensor& policy_cpu, const torch::Tensor& value_cpu) {
    const int64_t batch_size = policy_cpu.size(0);
    const float* policy = policy_cpu.data_ptr<float>();
    const float* value = value_cpu.data_ptr<float>();

    std::vector<Evaluation> evaluations(static_cast<size_t>(batch_size));
    for (int64_t i = 0; i < batch_size; ++i) {
      std::copy_n(policy + i * kActionCount, kActionCount,
                  evaluations[i].policy.begin());
      evaluations[i].value = value[i];
    }
    return evaluations;
  }

  CudaGraphSlot& GetOrCaptureGraph(int64_t batch_size) {
    auto it = graph_slots.find(batch_size);
    if (it != graph_slots.end()) return *it->second;

    auto slot = std::make_unique<CudaGraphSlot>(batch_size, device);
    slot->static_input.zero_();

    {
      c10::cuda::CUDAStreamGuard guard(slot->stream);

      auto run_step = [&]() {
        const c10::IValue output = module.forward({slot->static_input});
        const auto& elements = output.toTuple()->elements();
        // Convert to FP32 and normalize via softmax so probabilities sum to 1
        // within FP32 precision even though the model runs in FP16.
        slot->static_policy.copy_(
            torch::softmax(elements[0].toTensor().to(torch::kFloat32), 1));
        slot->static_value.copy_(elements[1].toTensor().to(torch::kFloat32));
      };

      // Warm up cuDNN heuristics and the CUDA caching allocator on this stream.
      for (int i = 0; i < 3; ++i) {
        run_step();
      }
      slot->stream.synchronize();

      slot->graph.capture_begin();
      run_step();
      slot->graph.capture_end();
    }

    CudaGraphSlot& ref = *slot;
    graph_slots.emplace(batch_size, std::move(slot));
    return ref;
  }

  std::vector<Evaluation> EvaluateBatchCuda(
      const std::vector<GamePosition>& positions) {
    const int64_t batch_size = static_cast<int64_t>(positions.size());
    CudaGraphSlot& slot = GetOrCaptureGraph(batch_size);

    EncodePositionsInto(positions, slot.host_input.data_ptr<float>());

    {
      c10::cuda::CUDAStreamGuard guard(slot.stream);
      slot.static_input.copy_(slot.host_input, /*non_blocking=*/true);
      slot.graph.replay();
      slot.host_policy.copy_(slot.static_policy, /*non_blocking=*/true);
      slot.host_value.copy_(slot.static_value, /*non_blocking=*/true);
      slot.stream.synchronize();
    }

    return CopyToEvaluations(slot.host_policy, slot.host_value);
  }
};

PolicyValueNetwork::PolicyValueNetwork(const std::string& model_path,
                                       Device device)
    : impl_(std::make_unique<Impl>()) {
  if (device == Device::kCuda) {
    if (!torch::cuda::is_available()) {
      throw std::runtime_error(
          "AI requires a CUDA-capable NVIDIA GPU and a compatible driver");
    }
    impl_->device = torch::Device(torch::kCUDA);
  } else {
    impl_->device = torch::Device(torch::kCPU);
  }

  try {
    impl_->module = torch::jit::load(model_path, impl_->device);
    impl_->module.eval();
    ValidateModel();

    if (device == Device::kCuda) {
      at::globalContext().setBenchmarkCuDNN(true);
      at::globalContext().setAllowTF32CuBLAS(true);
      at::globalContext().setAllowTF32CuDNN(true);

      impl_->module.to(torch::kHalf);
      impl_->module = torch::jit::freeze(impl_->module);
      impl_->use_cuda_opt = true;

      // Capture and validate batch=1 graph immediately during initialization.
      c10::InferenceMode inference_mode;
      const auto evaluations = impl_->EvaluateBatchCuda({GamePosition()});
      if (evaluations.size() != 1 || !IsValidEvaluation(evaluations.front())) {
        throw std::runtime_error(
            "AI model returned invalid probabilities or value in FP16 mode");
      }
    }
  } catch (const std::exception& e) {
    throw std::runtime_error("Failed to initialize AI model '" + model_path +
                             "': " + e.what());
  }
}

PolicyValueNetwork::~PolicyValueNetwork() = default;

// Runs a warm-up pass and verifies model output shapes and value ranges.
void PolicyValueNetwork::ValidateModel() {
  c10::InferenceMode inference_mode;

  const c10::IValue output = impl_->ForwardCpu({GamePosition()});
  if (!output.isTuple() || output.toTuple()->elements().size() != 2) {
    throw std::runtime_error("AI model must return (log_policy, value)");
  }

  const auto& elements = output.toTuple()->elements();
  if (!elements[0].isTensor() || !elements[1].isTensor()) {
    throw std::runtime_error("AI model outputs must be tensors");
  }

  const torch::Tensor log_policy = elements[0].toTensor();
  const torch::Tensor value = elements[1].toTensor();
  if (log_policy.sizes() != c10::IntArrayRef({1, kActionCount}) ||
      value.sizes() != c10::IntArrayRef({1, 1}) ||
      log_policy.scalar_type() != torch::kFloat32 ||
      value.scalar_type() != torch::kFloat32) {
    throw std::runtime_error(
        "AI model requires float32 outputs shaped [1,225] and [1,1]");
  }

  if (!IsValidEvaluation(Impl::ToEvaluations(output).front())) {
    throw std::runtime_error(
        "AI model returned invalid probabilities or value");
  }
}

Evaluation PolicyValueNetwork::Evaluate(const GamePosition& position) {
  return EvaluateBatch({position}).front();
}

std::vector<Evaluation> PolicyValueNetwork::EvaluateBatch(
    const std::vector<GamePosition>& positions) {
  if (positions.empty()) return {};

  c10::InferenceMode inference_mode;
  std::vector<Evaluation> evaluations =
      impl_->use_cuda_opt ? impl_->EvaluateBatchCuda(positions)
                          : Impl::ToEvaluations(impl_->ForwardCpu(positions));
  assert(evaluations.size() == positions.size());
  assert(std::all_of(evaluations.begin(), evaluations.end(),
                     IsValidEvaluation));
  return evaluations;
}
