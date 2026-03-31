import argparse
import os

from predictor import ImagePredictor
from utils import load_config, setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Command line image classifier")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    logger = setup_logger(
        log_file=config["paths"]["log_file"],
        level=config["logging"]["level"]
    )

    if not os.path.exists(args.image):
        logger.error(f"Image not found: {args.image}")
        return

    try:
        predictor = ImagePredictor(
            model_name=config["model"]["name"],
            pretrained=config["model"]["pretrained"],
            topk=config["predict"]["topk"]
        )

        results = predictor.predict(args.image)

        logger.info(f"Prediction results for image: {args.image}")
        for i, item in enumerate(results, start=1):
            logger.info(f"Top {i}: {item['label']} ({item['probability']:.4f})")

    except Exception as e:
        logger.exception(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()