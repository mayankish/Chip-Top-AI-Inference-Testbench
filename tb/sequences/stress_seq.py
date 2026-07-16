"""stress_seq.py -- runs a large number of random inferences while
tracking latency and throughput, with periodic ERROR_COUNT checks and
early termination on error (test_stress.py's scenario: 500 inferences,
seeds 500-999).

Author: Mayank Kumar Singh
Date: 2026-07-10
Version: 1.0
"""
from cocotb.triggers import RisingEdge
from cocotb.utils import get_sim_time

from tb import DEFAULT_POLL_TIMEOUT_CYCLES
from tb.golden.matmul_golden import generate_random_pair
from tb.sequences.base_sequence import ChipTopBaseSequence, fill_dma_burst_len_coverage

DEFAULT_CHECK_INTERVAL = 100

# Cycled across iterations to spread samples across
# back_to_back_cg.cp_gap_cycles' no_gap/short/medium/long bins (the
# dedicated BackToBackSeq run already covers no_gap on its own; a long
# stress run has plenty of iterations to spare for the other three).
GAP_CYCLE_OPTIONS = (0, 3, 10, 50)


class StressSeq(ChipTopBaseSequence):
    """Runs `count` random inferences (seeds seed_start ..
    seed_start+count-1), recording per-inference latency and checking
    ERROR_COUNT == 0 every `check_interval` inferences (raising
    immediately -- "early termination on error" per spec -- if it is
    ever nonzero).
    """

    def __init__(self, name, env, count, seed_start,
                 check_interval=DEFAULT_CHECK_INTERVAL):
        """Construct the sequence.

        Args:
            name: pyuvm sequence name.
            env: the ChipTopEnv instance.
            count: number of random inferences to run.
            seed_start: first seed; inference i uses seed
                seed_start + i.
            check_interval: how often (in inferences) to check
                ERROR_COUNT == 0.
        """
        super().__init__(name, env)
        self.count = count
        self.seed_start = seed_start
        self.check_interval = check_interval
        self.latencies_ns = []
        self.throughput_per_sec = 0.0

    async def body(self):
        """Fill burst_len coverage, then run all `count` inferences,
        recording latency and periodically checking ERROR_COUNT.
        """
        await fill_dma_burst_len_coverage(self.env)

        start_time_ns = get_sim_time(units="ns")
        for i in range(self.count):
            gap = GAP_CYCLE_OPTIONS[i % len(GAP_CYCLE_OPTIONS)]
            for _ in range(gap):
                await RisingEdge(self.env.dut.clk)

            weights, activations = generate_random_pair(seed=self.seed_start + i)

            t0 = get_sim_time(units="ns")
            await self.run_one(weights, activations, gap_cycles=gap)
            t1 = get_sim_time(units="ns")
            self.latencies_ns.append(t1 - t0)

            if (i + 1) % self.check_interval == 0:
                error_count = await self.env.csr_agent.read_reg("ERROR_COUNT")
                assert error_count == 0, (
                    f"StressSeq: ERROR_COUNT={error_count} after {i + 1}/{self.count} "
                    f"inferences -- terminating early"
                )

        end_time_ns = get_sim_time(units="ns")
        total_time_ns = end_time_ns - start_time_ns
        self.throughput_per_sec = (
            (self.count / total_time_ns) * 1.0e9 if total_time_ns > 0 else 0.0
        )

    def latency_stats(self):
        """Return (min, max, avg) inference latency in nanoseconds.

        Returns:
            Tuple of (min_ns, max_ns, avg_ns); all zero if no
            inferences have completed yet.
        """
        if not self.latencies_ns:
            return 0.0, 0.0, 0.0
        return (
            min(self.latencies_ns),
            max(self.latencies_ns),
            sum(self.latencies_ns) / len(self.latencies_ns),
        )
