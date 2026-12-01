"""
main.py - Exécute les étapes du pipeline via des arguments CLI.
Exemples : python3 main.py --prepare | --train | --evaluate | --predict
"""

import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn Modelling")
    parser.add_argument("--data", default="Churn_Modelling.csv", help="Chemin du CSV")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train and save the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--predict", action="store_true", help="Predict on test data")
    parser.add_argument("--save", action="store_true", help="Train then save the model")
    parser.add_argument("--load", action="store_true", help="Load the saved model")
    args = parser.parse_args()

    if not any(
        [args.prepare, args.train, args.evaluate, args.predict, args.save, args.load]
    ):
        parser.print_help()
        return

    x_train, x_test, y_train, y_test = prepare_data(args.data)

    if args.prepare:
        print(f"Data prepared. Train: {x_train.shape}, Test: {x_test.shape}")
    if args.train or args.save:
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")
    if args.evaluate:
        model = load_model()
        evaluate_model(model, x_test, y_test)
    if args.predict:
        preds = predict(x_test[:10])
        print(f"Predictions (10 premiers clients du test): {preds}")
    if args.load:
        load_model()


if __name__ == "__main__":
    main()
