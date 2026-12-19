"""Register one exact query from aligned RGB images and binary foreground masks."""

import argparse

import numpy as np

from .config import load_config
from .map_maintainer.object_map.instance_mapping.config import load_config as object_config
from .map_maintainer.object_map.instance_mapping.semantics import predefined
from .map_maintainer.object_map.instance_mapping.semantics.session import EncoderSession
from .map_maintainer.object_map.instance_mapping.semantics.search import validate_query_text, validate_threshold


def encode_pair(session, image_path, mask_path):
    from PIL import Image

    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        if image.size != mask.size or mask.mode not in ("1", "L"):
            raise ValueError("Supply a same-size grayscale binary mask")
        pixels = np.asarray(mask)
        if not np.isin(pixels, [0, 1, 255]).all() or not pixels.any():
            raise ValueError("Mask must contain foreground and use only 0/1 or 0/255 values")
        return session.encode(np.asarray(image.convert("RGB")), (pixels > 0)[None])[0]


def main(argv=None, *, prog=None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--query", required=True,
                        help="Exact name. The register-reference command also accepts it as the first argument.")
    parser.add_argument("--threshold", type=float,
                        help="Optional category override. Append preserves the previous setting if omitted.")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("RGB", "MASK"))
    parser.add_argument("--negative-pair", nargs=2, action="append", metavar=("RGB", "MASK"),
                        help="A confirmed non-target easily confused with this query. Repeat as needed.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replace", action="store_true", help="Replace all positive and negative views")
    mode.add_argument("--append", action="store_true", help="Add views to an existing name")
    args = parser.parse_args(argv)
    validate_query_text(args.query)
    if args.threshold is not None:
        validate_threshold(args.threshold)
    if not args.pair and not (args.append and args.negative_pair):
        parser.error("Supply --pair, or append negatives to an existing name")
    exists = predefined.bank_path(args.query).exists()
    if args.append and not exists:
        parser.error("--append requires an existing reference")
    if exists and not (args.append or args.replace):
        parser.error("Already registered. Use --append or --replace.")
    system = load_config(args.config, select_maps=False)
    options = object_config(system.l3["object_map"], models_dir=system.runtime["models_dir"]).textregion
    if not options.enabled:
        parser.error("Enable TextRegion before registering references")
    session = EncoderSession(options)
    def encode(pairs):
        return np.stack([encode_pair(session, *pair) for pair in pairs]) if pairs else None

    path = predefined.save(args.query, encode(args.pair), options, args.threshold, replace=args.replace,
                           negatives=encode(args.negative_pair), append=args.append)
    ref = predefined.lookup(args.query, options)
    count = len(ref.negatives) if ref.negatives is not None else 0
    print(f"Registered {args.query!r}: {len(ref.features)} positive, {count} negative at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
