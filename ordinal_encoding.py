import pandas as pd
import sys

from sklearn.preprocessing import OrdinalEncoder
from log_code import setup_logging

logger = setup_logging("ordinal_encoding")


def ordinal_encoding(X_train, X_test):

    try:

        X_train = X_train.copy()
        X_test = X_test.copy()

        logger.info("================ ORDINAL ENCODING =================")

        categorical_columns = X_train.select_dtypes(
            include=["object", "category"]
        ).columns

        logger.info(
            f"Categorical Columns for Ordinal Encoding : "
            f"{list(categorical_columns)}"
        )

        if len(categorical_columns) == 0:

            logger.info("No categorical columns found")

            return X_train, X_test

        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

        X_train[categorical_columns] = encoder.fit_transform(
            X_train[categorical_columns]
        )

        X_test[categorical_columns] = encoder.transform(
            X_test[categorical_columns]
        )

        logger.info(
            f"After Ordinal Encoding Train : {X_train.shape}"
        )

        logger.info(
            f"After Ordinal Encoding Test : {X_test.shape}"
        )

        return X_train, X_test


    except Exception as e:
        error_lineno, error_type, error_message = sys.exc_info()
        logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")