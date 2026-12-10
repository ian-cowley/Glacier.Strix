#include "../src/engine_internal.h"

#include <cstdio>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

void test_disabled_router() {
    std::printf("[test] 1. Disabled HybridDrafterRouter preserves DFlash2 at all positions...\n");
    strix::HybridDrafterRouter router;
    router.configure(false, 8192);
    EXPECT_TRUE(router.should_use_dflash2(0, true, true), "disabled router uses DFlash2 at pos=0");
    EXPECT_TRUE(router.should_use_dflash2(16384, true, true), "disabled router uses DFlash2 at pos=16384");
    for (int i = 0; i < 16; ++i) router.record_dflash2_pass(1, true);
    EXPECT_TRUE(router.should_use_dflash2(100, true, true), "disabled router never switches on low emitted");
    EXPECT_TRUE(!router.should_use_dflash2(100, false, true), "without DFlash2, routes to MTP");
}

void test_long_ctx_gate() {
    std::printf("[test] 2. pos >= drafter_long_ctx routes directly to blk.40 MTP...\n");
    strix::HybridDrafterRouter router;
    router.configure(true, 8192);
    EXPECT_TRUE(router.should_use_dflash2(8191, true, true), "pos=8191 < 8192 uses DFlash2");
    EXPECT_TRUE(!router.should_use_dflash2(8192, true, true), "pos=8192 >= 8192 routes to blk.40 MTP");
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::SwitchedMtp, "state is SwitchedMtp");

    router.configure(true, 4096);
    EXPECT_TRUE(router.should_use_dflash2(4095, true, true), "pos=4095 < 4096 uses DFlash2");
    EXPECT_TRUE(!router.should_use_dflash2(4096, true, true), "pos=4096 >= 4096 routes to blk.40 MTP");
}

void test_probation_prose_switch() {
    std::printf("[test] 3. 8-pass probation prose regime (< 2.25 tok/pass & < 42%% acc) switches to blk.40 MTP...\n");
    strix::HybridDrafterRouter router;
    router.configure(true, 8192);

    // 7 passes emitting 2 tokens each (1/3 accepted) = 14 tokens; still in Probation
    for (int p = 0; p < 7; ++p) {
        EXPECT_TRUE(router.should_use_dflash2(100 + p * 2, true, true), "probation pass uses DFlash2");
        router.record_dflash2_pass(2, true, /*n_accepted=*/1, /*n_drafted=*/3);
        EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::Probation, "still Probation before 8th pass");
    }
    // 8th pass emits 3 tokens (2/3) -> total 17 / 8 = 2.125 < 2.25, accept 9/24 = 37.5% < 42% -> switch to blk.40 MTP
    EXPECT_TRUE(router.should_use_dflash2(114, true, true), "8th pass still uses DFlash2");
    router.record_dflash2_pass(3, true, /*n_accepted=*/2, /*n_drafted=*/3);
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::SwitchedMtp, "17/8 < 2.25 and 37.5% < 42% must switch to MTP");
    EXPECT_TRUE(!router.should_use_dflash2(117, true, true), "remainder of turn routes to blk.40 MTP");
    EXPECT_TRUE(!router.should_use_dflash2(500, true, true), "stays on blk.40 MTP for remainder of turn");

    // 50% accept on depth=3 (e.g. 2.375 tok/pass on rare code) locks into LockedDFlash instead of premature switch
    router.reset_turn();
    for (int p = 0; p < 5; ++p) {
        router.record_dflash2_pass(2, true, /*n_accepted=*/1, /*n_drafted=*/3);
    }
    for (int p = 5; p < 8; ++p) {
        router.record_dflash2_pass(3, true, /*n_accepted=*/2, /*n_drafted=*/3);
    }
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::LockedDFlash, "2.375 tok/pass / 45.8% accept locks DFlash2");

    // New turn resets probation cleanly
    router.reset_turn();
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::Probation, "reset_turn restores Probation");
    EXPECT_TRUE(router.passes == 0 && router.emitted == 0 && router.probation_accepted == 0, "reset_turn zeroes counters");
    EXPECT_TRUE(router.should_use_dflash2(100, true, true), "new turn starts on DFlash2");
}

void test_probation_code_lock_and_long_ctx_transition() {
    std::printf("[test] 4. 8-pass probation code/tool regime (>= 2.50 tok/pass) locks DFlash2...\n");
    strix::HybridDrafterRouter router;
    router.configure(true, 8192);

    // Exact boundary: 4*3 + 4*2 = 20 emitted over 8 passes = 2.50 >= 2.50 -> LockedDFlash
    for (int p = 0; p < 4; ++p) {
        EXPECT_TRUE(router.should_use_dflash2(200 + p * 3, true, true), "probation pass uses DFlash2");
        router.record_dflash2_pass(3, true);
    }
    for (int p = 4; p < 8; ++p) {
        EXPECT_TRUE(router.should_use_dflash2(212 + p * 2, true, true), "probation pass uses DFlash2");
        router.record_dflash2_pass(2, true);
    }
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::LockedDFlash, "20/8 == 2.50 must lock DFlash2");

    // Healthy passes keep LockedDFlash while pos < drafter_long_ctx
    for (int p = 0; p < 5; ++p) {
        router.record_dflash2_pass(3, true);
        EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::LockedDFlash, "healthy passes stay LockedDFlash");
        EXPECT_TRUE(router.should_use_dflash2(500 + p, true, true), "locked DFlash2 stays on DFlash2 < long_ctx");
    }

    // Continuous adaptive gating: sustained low acceptance (ema_emitted < 2.00 for kLowStreakTrigger passes) switches to MTP
    for (int p = 0; p < 12 && router.state == strix::HybridDrafterRouter::State::LockedDFlash; ++p) {
        router.record_dflash2_pass(1, true);
    }
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::SwitchedMtp, "sustained low EMA switches LockedDFlash to SwitchedMtp");
    EXPECT_TRUE(!router.should_use_dflash2(520, true, true), "after EMA switch, routes to blk.40 MTP");

    // Re-probe cooldown (24 MTP rounds) re-enters 4-pass Probation and can re-lock DFlash2
    for (int m = 0; m < strix::HybridDrafterRouter::kReprobeCooldown - 1; ++m) {
        router.record_mtp_pass(520 + m, 2);
        EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::SwitchedMtp, "stays SwitchedMtp during re-probe cooldown");
    }
    router.record_mtp_pass(550, 2);
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::Probation, "re-enters Probation after cooldown");
    EXPECT_TRUE(router.target_passes == strix::HybridDrafterRouter::kReprobePasses, "re-probe uses shorter kReprobePasses");
    for (int p = 0; p < strix::HybridDrafterRouter::kReprobePasses; ++p) {
        EXPECT_TRUE(router.should_use_dflash2(560 + p * 3, true, true), "re-probe uses DFlash2");
        router.record_dflash2_pass(3, true);
    }
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::LockedDFlash, "successful re-probe re-locks DFlash2");

    // Crossing drafter_long_ctx mid-turn still routes permanently to blk.40 MTP
    EXPECT_TRUE(!router.should_use_dflash2(8192, true, true), "locked DFlash2 routes to MTP once pos >= 8192");
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::SwitchedMtp, "state transitions to SwitchedMtp at long_ctx");
    router.record_mtp_pass(8200, 2);
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::SwitchedMtp, "long_ctx switch does not re-probe");
}

void test_no_mtp_guardrail() {
    std::printf("[test] 5. Fallback guardrail when blk.40 MTP is disabled (can_mtp=false)...\n");
    strix::HybridDrafterRouter router;
    router.configure(true, 8192);
    for (int p = 0; p < 8; ++p) router.record_dflash2_pass(1, /*can_mtp=*/false);
    EXPECT_TRUE(router.state == strix::HybridDrafterRouter::State::LockedDFlash, "cannot switch if can_mtp=false");
    EXPECT_TRUE(router.should_use_dflash2(100, true, false), "stays on DFlash2 if can_mtp=false");
    EXPECT_TRUE(router.should_use_dflash2(16384, true, false), "stays on DFlash2 at long ctx if can_mtp=false");
}

} // namespace

int main() {
    test_disabled_router();
    test_long_ctx_gate();
    test_probation_prose_switch();
    test_probation_code_lock_and_long_ctx_transition();
    test_no_mtp_guardrail();

    if (g_failures == 0) {
        std::printf("[PASS] All HybridDrafterRouter unit tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d test assertion(s) failed.\n", g_failures);
    return 1;
}
