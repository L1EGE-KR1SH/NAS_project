
import argparse

from src.inference.predictor import ImagePredictor


CLASS_NAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions"
}


def main():
    parser = argparse.ArgumentParser(
        description="Classify a skin lesion image using the Baseline CNN."
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input image"
    )

    args = parser.parse_args()

    try:
        predictor = ImagePredictor()
        results = predictor.predict(args.image)

        predicted_class = results["predicted_class"]

        print("\n" + "=" * 50)
        print("       HAM10000 SKIN LESION CLASSIFICATION")
        print("=" * 50)

        print(f"\nImage: {args.image}")

        print("\nPREDICTION")
        print("-" * 50)

        print(
            f"Predicted Class: "
            f"{CLASS_NAMES.get(predicted_class, predicted_class)}"
        )

        print(f"Class Code: {predicted_class}")
        print(f"Confidence: {results['confidence']:.2f}%")

        print("\nCLASS PROBABILITIES")
        print("-" * 50)

        sorted_results = sorted(
            results["probabilities"].items(),
            key=lambda item: item[1],
            reverse=True
        )

        for class_code, probability in sorted_results:
            class_name = CLASS_NAMES.get(class_code, class_code)

            print(
                f"{class_name:<28} "
                f"{probability:>7.2f}%"
            )

        print("\n" + "=" * 50)
        print("Research prototype only. Not a medical diagnosis.")
        print("=" * 50)

    except Exception as error:
        print(f"\nERROR: {error}")


if __name__ == "__main__":
    main()