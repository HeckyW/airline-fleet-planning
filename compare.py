"""Generate the README chart and compare the operating plans."""
from pathlib import Path
import numpy as np
import planner as p


def compare():
    v = p.scores(p.sample(60, 42))
    test = p.sample(10000, 43)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" font-family="sans-serif" fill="#163249">',
           '<rect width="960" height="470" fill="white"/>',
           '<text x="20" y="27" font-size="18" font-weight="bold">Aircraft rotations from Amsterdam · UTC</text>',
           '<text x="20" y="49" font-size="14">S = 110 seats     L = 180 seats     Grey = minimum turnaround at the hub</text>']
    for n, turn in enumerate((35, 40, 45, 50, 60)):
        plan = p.assign(v, turn=turn)
        names = p.tails(plan, turn=turn)
        margin, spill = p.evaluate(plan, test)
        duties = len(p.pair_crews(plan))
        print(f"{turn} min | EUR {margin.mean():,.0f} | {spill.mean():.1f} unserved | {duties} duties")
        if turn not in (40, 45):
            continue
        top = 80 if turn == 40 else 285
        svg.append(f'<text x="20" y="{top}" font-weight="bold">{turn} minutes · EUR {margin.mean():,.0f} per day · {duties} duties</text>')
        for hour in range(6, 25, 3):
            x = 70 + (hour - 6)*45
            svg.append(f'<path d="M{x} {top+25}v132" stroke="#dedede"/>')
            svg.append(f'<text x="{x}" y="{top+20}" text-anchor="middle" font-size="12">{hour:02}:00</text>')
        for j, tail in enumerate(("S1", "S2", "L1", "L2")):
            y = top + 32 + j*33
            colour = "#08776f" if j < 2 else "#18578f"
            svg.append(f'<text x="20" y="{y+18}">{tail}</text>')
            for i, name in enumerate(names):
                if tail != name:
                    continue
                x = 70 + (p.START[i]-360)*0.75
                w = (p.END[i]-p.START[i])*0.75
                svg.append(f'<rect x="{x+w}" y="{y}" width="{turn*0.75}" height="26" fill="#d4dfe8"/>')
                svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="26" rx="3" fill="{colour}"/>')
                city = p.rows[i]["city"]
                svg.append(f'<text x="{x+w/2}" y="{y+18}" text-anchor="middle" fill="white" font-size="14">{city}</text>')
    Path("schedule.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")


if __name__ == "__main__":
    compare()
