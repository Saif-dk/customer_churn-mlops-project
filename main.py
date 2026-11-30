import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():

    # Create command-line argument parser
    parser = argparse.ArgumentParser(description="Machine Learning Pipeline")

    # Define available commands
    parser.add_argument("--prepare", action="store_true", help="Prepare the dataset")

    parser.add_argument("--train", action="store_true", help="Train and save the model")

    parser.add_argument(
        "--evaluate", action="store_true", help="Evaluate the trained model"
    )

    parser.add_argument("--load", action="store_true", help="Load a saved model")

    args = parser.parse_args()

    # Prepare data
    if args.prepare:
        prepare_data()
        print("Data prepared.")

    # Train and save model
    if args.train:
        x_train, x_test, y_train, y_test = prepare_data()

        model = train_model(x_train, y_train)

        save_model(model)

        print("Model trained and saved.")

    # Evaluate model
    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()

        model = load_model()

        evaluate_model(model, x_test, y_test)

    # Load model
    if args.load:
        model = load_model()


if __name__ == "__main__":
    main()
