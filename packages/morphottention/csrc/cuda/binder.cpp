#include "dispatch.h"
#include "registration.h"

#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("forward(Tensor X, Tensor W_phi, Tensor gate_q, Tensor gate_k, Tensor W_V, "
          "int H, int cube_m, float scale, bool causal, int score=0, Tensor? W_k=None, "
          "Tensor? scales=None, bool mask_diag=False) -> Tensor[]");

    m.def("backward(Tensor grad_out, Tensor X, Tensor W_phi, Tensor gate_q, Tensor gate_k, "
          "Tensor W_V, Tensor out, Tensor lse, int H, int cube_m, float scale, bool causal, int score=0, "
          "Tensor? W_k=None, Tensor? scales=None, bool mask_diag=False) -> Tensor[]");
}

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, m) {
    m.impl("forward", TORCH_BOX(&forward));
    m.impl("backward", TORCH_BOX(&backward));
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
