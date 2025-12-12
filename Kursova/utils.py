def sum_format(x, _pos):
    if x >= 1_000_000:
        return f"${x/1_000_000:.1f}M"
    elif x >= 1_000:
        return f"${x/1_000:.0f}K"
    else:
        return f"${x:.0f}"
    
def money_format(value):
    return "$ " + f"{int(value):,}".replace(",", " ")