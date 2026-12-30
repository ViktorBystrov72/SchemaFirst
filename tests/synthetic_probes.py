"""Minimal independent input for the memory test. Never read a historical pilot."""


def pilot_memory():
    def record(method):
        return dict(
            method=method,
            ids=[1, 2, 3, 4, 5],
            peak=50,
            log=[["prefill"], [method, [], [], 0]],
        )

    def probe(pair):
        runs = [record("ar")]
        if pair:
            runs.extend(
                record(method)
                for method in (
                    "dflash",
                    "schema",
                    "wrong",
                    "header",
                    "schema",
                    "dflash",
                    "dflash",
                )
            )
        return dict(
            prompt=[11, 12], full=[1, 2, 3, 4, 5], reference=[1, 2, 3, 4, 5], runs=runs
        )

    return (
        dict(stages=[1, 21], probes=[probe(False), probe(False)]),
        dict(stages=[1, 21, 31], probes=[probe(True), probe(True)]),
    )
