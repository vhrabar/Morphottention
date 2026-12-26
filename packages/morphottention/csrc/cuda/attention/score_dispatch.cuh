#ifndef MORPHOTTENTION_SCORE_DISPATCH_CUH
#define MORPHOTTENTION_SCORE_DISPATCH_CUH

#include "attention.cuh"
#include "scores.cuh"

#include <cstdint>

/**
 * Whether the 64/64 kernels are faster with tiles of 32 rows than of 64.
 *
 * @param N sequence length
 * @return whether to use Config64x64Short
 */
inline bool prefers_short_tiles(const int N) {
    constexpr int MAX_TILES = 7; // tiles of 32 rows, 224 tokens
    const int tiles = (N + 31) / 32;
    return tiles % 2 == 1 && tiles <= MAX_TILES;
}

/**
 * Calls launch with the policy of a score and the config of the given sizes, so that all launchers share one list of
 * kernels.
 *
 * @tparam Launch type of launch
 * @param score      score to use
 * @param cube_m     cube width per head
 * @param head_dim_v value width per head
 * @param N          sequence length, which decides between tile sizes
 * @param launch     callable that takes a score policy and a KernelConfig, both only for their type
 * @throws std::runtime_error on an unknown score or if there is no kernel for the sizes
 */
template <typename Launch>
static void dispatch(const morph::ScoreKind score, const int cube_m, const int head_dim_v, const int N,
                     const Launch& launch) {
    const auto with_policy = [&](auto policy) {
        const auto fits = [&](auto config) {
            return cube_m == decltype(config)::CUBE_M && head_dim_v == decltype(config)::HEAD_DIM_V;
        };
        if (fits(Config16x16{})) {
            launch(policy, Config16x16{});
        } else if (fits(Config32x32{})) {
            launch(policy, Config32x32{});
        } else if (fits(Config64x48{})) {
            launch(policy, Config64x48{});
        } else if (fits(Config64x64{})) {
            if (prefers_short_tiles(N)) {
                launch(policy, Config64x64Short{});
            } else {
                launch(policy, Config64x64{});
            }
        } else if (fits(Config128x64{})) {
            launch(policy, Config128x64{});
        } else if (fits(Config128x128{})) {
            launch(policy, Config128x128{});
        } else {
            STD_TORCH_CHECK(
                false,
                "there are kernels for (cube_m, D / H) of (16, 16), (32, 32), (64, 48), (64, 64), (128, 64) "
                "and (128, 128), got (",
                cube_m, ", ", head_dim_v, ")");
        }
    };
    switch (score) {
    case morph::ScoreKind::SoftHamming:
        with_policy(morph::SoftHamming{});
        return;
    case morph::ScoreKind::Shared:
        with_policy(morph::Shared{});
        return;
    case morph::ScoreKind::Separate:
        with_policy(morph::Separate{});
        return;
    case morph::ScoreKind::ProductJaccard:
        with_policy(morph::ProductJaccard{});
        return;
    case morph::ScoreKind::WeightedL1:
        with_policy(morph::WeightedL1{});
        return;
    case morph::ScoreKind::MinMaxJaccard:
        with_policy(morph::MinMaxJaccard{});
        return;
    }
    STD_TORCH_CHECK(false, "Unknown score ", static_cast<int64_t>(score));
}

#endif // MORPHOTTENTION_SCORE_DISPATCH_CUH
