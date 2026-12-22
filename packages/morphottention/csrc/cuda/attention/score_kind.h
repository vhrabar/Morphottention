#ifndef MORPHOTTENTION_SCORE_KIND_H
#define MORPHOTTENTION_SCORE_KIND_H

#include <cstdint>

namespace morph {

/**
 * Scores the launchers can select.
 */
enum class ScoreKind : int64_t {
    SoftHamming = 0,    /**< morph::SoftHamming */
    Shared = 1,         /**< morph::Shared */
    Separate = 2,       /**< morph::Separate */
    ProductJaccard = 3, /**< morph::ProductJaccard */
    WeightedL1 = 4,     /**< morph::WeightedL1 */
    MinMaxJaccard = 5,  /**< morph::MinMaxJaccard */
};

} // namespace morph

#endif // MORPHOTTENTION_SCORE_KIND_H
