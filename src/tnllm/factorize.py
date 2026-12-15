"""Choose compact, balanced factorizations for MPO dimensions."""


def _floor_root(value: int, degree: int) -> int:
    lower = 1
    upper = 1 << ((value.bit_length() + degree - 1) // degree)
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if middle**degree <= value:
            lower = middle
        else:
            upper = middle
    return lower


def _bounded_factors(
    size: int, count: int, lower: int, upper: int
) -> tuple[int, ...] | None:
    if not lower**count <= size <= upper**count:
        return None
    if size == lower**count:
        return (lower,) * count
    if count == 1:
        return (size,)

    limit = min(upper, _floor_root(size, count))
    for factor in range(limit, lower - 1, -1):
        quotient, remainder = divmod(size, factor)
        if remainder == 0:
            tail = _bounded_factors(quotient, count - 1, factor, upper)
            if tail is not None:
                return (factor, *tail)
    return None


def factorize(size: int, factors: int = 3) -> tuple[int, ...]:
    """Return ascending factors whose product is the padded dimension.

    Use the smallest product at least as large as size for which the largest
    factor is at most twice the smallest. Break ties by maximizing the
    smallest factor, then the next smallest, and so on.
    """
    if size < 1 or factors < 1:
        raise ValueError("size and factors must be positive")
    if factors == 1:
        return (size,)

    padded = size
    while True:
        root = _floor_root(padded, factors)
        for smallest in range(root, (root + 1) // 2 - 1, -1):
            quotient, remainder = divmod(padded, smallest)
            if remainder == 0:
                tail = _bounded_factors(quotient, factors - 1, smallest, 2 * smallest)
                if tail is not None:
                    return (smallest, *tail)
        padded += 1
