"""Regenerate the two print figures from the final CARE-OPD paper."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", nargs="?", default="all", choices=["all", "radar", "method"])
    figure = parser.parse_args().figure
    if figure in ("radar", "all"):
        import plot_radar_9pt
        plot_radar_9pt.draw()
    if figure in ("method", "all"):
        import plot_method_9pt
        plot_method_9pt.draw()


if __name__ == "__main__":
    main()
