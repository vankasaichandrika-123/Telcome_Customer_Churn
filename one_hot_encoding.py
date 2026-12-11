import pandas as pd
import sys

from sklearn.preprocessing import OneHotEncoder
from log_code import setup_logging

logger = setup_logging("one_hot_encoding")


def one_hot_encoding(X_train, X_test):

    try:

        X_train = X_train.copy()
        X_test = X_test.copy()

        logger.info("================ ONE HOT ENCODING =================")

        categorical_columns = X_train.select_dtypes(
            include=["object", "category"]
        ).columns

        logger.info(
            f"Categorical Columns for One Hot Encoding : "
            f"{list(categorical_columns)}"
        )

        if len(categorical_columns) == 0:

            logger.info("No categorical columns found")

            return X_train, X_test

        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        train_encoded = encoder.fit_transform(
            X_train[categorical_columns]
        )

        test_encoded = encoder.transform(
            X_test[categorical_columns]
        )

        encoded_columns = encoder.get_feature_names_out(
            categorical_columns
        )

        train_encoded = pd.DataFrame(
            train_encoded,
            columns=encoded_columns,
            index=X_train.index
        )

        test_encoded = pd.DataFrame(
            test_encoded,
            columns=encoded_columns,
            index=X_test.index
        )

        X_train = X_train.drop(
            columns=categorical_columns
        )

        X_test = X_test.drop(
            columns=categorical_columns
        )

        X_train = pd.concat(
            [X_train, train_encoded],
            axis=1
        )

        X_test = pd.concat(
            [X_test, test_encoded],
            axis=1
        )

        logger.info(
            f"After One Hot Encoding Train : {X_train.shape}"
        )

        logger.info(
            f"After One Hot Encoding Test : {X_test.shape}"
        )

        return X_train, X_test


    except Exception as e:
        error_lineno, error_type, error_message = sys.exc_info()
        logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")