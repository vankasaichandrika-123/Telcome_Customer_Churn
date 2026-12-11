import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

from scipy.stats import yeojohnson
from log_code import setup_logging
logger = setup_logging("var_outlier")
from sklearn.ensemble import IsolationForest


def transformation_outlier(X_train, X_test):

    try:

        X_train = X_train.copy()
        X_test = X_test.copy()
        logger.info(f"==========Train DataSet==========================")
        logger.info(f"{X_train.shape} : \n : {X_train.columns}")
        logger.info(f"==========Test DataSet==========================")
        logger.info(f"{X_test.shape} : \n : {X_test.columns}")
        logger.info(f"=========== BEST TRANSFORMATION SELECTED FROM GOOGLE COLAB ===================")

        best_transformations = {
            "SeniorCitizen": "original",
            "tenure": "original",
            "MonthlyCharges": "original",

            # Colab result:
            # TotalCharges -> Log is BEST
            "TotalCharges_rand": "log"}

        logger.info(f"=========== Best Variable Transformation ===================")

        for i in X_train.columns:
            method = best_transformations.get(i, "original")
            logger.info(f"Column : {i} | Best Transformation : {method}")

        # ORIGINAL

            if method == "original":
                logger.info(f"{i} -> Original technique selected")


        # LOG

            elif method == "log":
                logger.info( f"{i} -> Log Transformation selected" )

                X_train[i + "_log"] = np.log1p(X_train[i +"_final"])
                X_test[i + "_log"] = np.log1p(X_test[i +"_final"])

                X_train = X_train.drop(i, axis=1)
                X_test = X_test.drop(i, axis=1)



        # RECIPROCAL

            elif method == "reciprocal":
                logger.info(f"{i} -> Reciprocal Transformation selected")
                X_train[i + "_reciprocal"] = 1 / X_train[i]
                X_test[i + "_reciprocal"] = 1 / X_test[i]
                X_train = X_train.drop(i, axis=1)
                X_test = X_test.drop(i, axis=1)


        # SQUARE ROOT

            elif method == "sqrt":

                logger.info(f"{i} -> Square Root Transformation selected")
                X_train[i + "_sqrt"] = np.sqrt(X_train[i])
                X_test[i + "_sqrt"] = np.sqrt(X_test[i])
                X_train = X_train.drop(i, axis=1)
                X_test = X_test.drop(i, axis=1)


        # CUBE ROOT

            elif method == "cube_root":

                logger.info(f"{i} -> Cube Root Transformation selected")
                X_train[i + "_cube"] = np.cbrt(X_train[i])
                X_test[i + "_cube"] = np.cbrt(X_test[i])
                X_train = X_train.drop(i, axis=1)
                X_test = X_test.drop(i, axis=1)


        # EXPONENTIAL

            elif method == "exponential":

                logger.info(f"{i} -> Exponential Transformation selected")
                X_train[i + "_exp"] = np.exp(X_train[i])
                X_test[i + "_exp"] = np.exp(X_test[i])

                X_train = X_train.drop(i, axis=1)
                X_test = X_test.drop(i, axis=1)


        # YEO-JOHNSON

            elif method == "yeo-johnson":

                logger.info(f"{i} -> Yeo-Johnson Transformation selected")
                X_train[i + "_yeo"], lambda_train = yeojohnson(X_train[i])
                X_test[i + "_yeo"], lambda_test = yeojohnson(X_test[i])
                logger.info(f"{i} -> Train Lambda : {lambda_train}")
                logger.info(f"{i} -> Test Lambda : {lambda_test}")

                X_train = X_train.drop(i, axis=1)
                X_test = X_test.drop(i, axis=1)

        # TRANSFORMATION COMPLETED

        logger.info("======================= BEST TRANSFORMATION COMPLETED =======================")
        logger.info(f"=====Train Dataset After Transformation======")
        logger.info(f"{X_train.shape} : \n : {X_train.columns}")
        logger.info(f"=====Test Dataset After Transformation======")
        logger.info( f"{X_test.shape} : \n : {X_test.columns}")



        # OUTLIER HANDLING


        logger.info("======================= Outlier Handling =======================")

        # Best technique selected after comparison
        best_outlier_technique = "isolation_forest"

        logger.info(f"BEST OUTLIER TECHNIQUE : {best_outlier_technique}")


        # ISOLATION FOREST


        if best_outlier_technique == "isolation_forest":

            logger.info( "======================= Isolation Forest =======================")

            iso = IsolationForest( contamination=0.05, random_state=42)

            before_rows = X_train.shape[0]

            outlier = iso.fit_predict(X_train)

            X_train = X_train[outlier == 1]
            # y_train = y_train.loc[X_train.index]
            after_rows = X_train.shape[0]

            removed_rows = before_rows - after_rows

            logger.info( f"Before Isolation Forest : {before_rows}")

            logger.info( f"After Isolation Forest : {after_rows}")

            logger.info( f"Removed Outliers : {removed_rows}")

        logger.info("======================= FINAL DATASET =======================")
        logger.info(f"Final Train Dataset : {X_train.shape}")
        logger.info(f"Final Train Columns : {X_train.columns}")
        logger.info(f"Final Test Dataset : {X_test.shape}")
        logger.info(f"Final Test Columns : {X_test.columns}")


        return X_train, X_test

    except Exception as e:
            error_lineno, error_type, error_message = sys.exc_info()
            logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")
















# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
import seaborn as sns
import os
# import sys
# from scipy.stats import  yeojohnson
 # def transformation_outlier(X_train ,X_test):
 #      # try:
         # X_train = X_train.copy()
         #   X_test = X_test.copy()
         #   logger.info(f"==========Train DataSet==========================")
#          logger.info(f"{X_train.shape} : \n : {X_train.columns}")
#          logger.info(f"==========Test DataSet==========================")
#          logger.info(f"{X_test.shape} : \n : {X_test.columns}")
#          logger.info(f"=========== BEST TRANSFORMATION SELECTED FROM GOOGLE COLAB===================")
#          best_transformations = {
#              "SeniorCitizen": "original",
#              "tenure": "original",
#              "MonthlyCharges": "original",
#              # Colab result:
#              # TotalCharges -> Log is BEST
#              "TotalCharges_rand": "log"
#          }
#          logger.info(f"===========Best Variable Transformation==================================== ")
#          for i in X_train.columns:
#              method = best_transformations.get(i, "original")
#
#          logger.info( f"Column : {i} | Best Transformation : {method}")
#          # for i in X_train.columns:
#          #     plt.figure(figsize=(5, 3))
#          #     plt.title(i)
#          #     X_train[i].plot(kind = 'kde')
#          #     plt.show()
#          #
#          # # Outlier
#          # for i in X_train.columns:
#          #     plt.figure(figsize=(5, 3))
#          #     plt.title(i)
#          #     sns.boxplot(x = X_train[i])
#          #     plt.show()
#          logger.info(f"=========Original==========================================")
#          if method == "Original":
#             logger.info(f"{i} -> Original technique selected")
#          logger.info(f"=========================Log=====================================")
#          X_train[i + "_log"] = np.log1p(X_train[i + "_final"])
#          X_test[i + "_log"] = np.log1p(X_test[i + "_final"])
#
#          X_train = X_train.drop(i + "_final", axis=1)
#          X_test = X_test.drop(i + "_final", axis=1)
#          logger.info(f"===================================RECIPROCAL==================================")
#          elif method == "reciprocal":
#          logger.info(f"{i} -> Reciprocal Transformation selected")
#
#          X_train[i] = 1 / X_train[i]
#          X_test[i] = 1 / X_test[i]
#          logger.info(f"=======================Square Root Transformation=======================")
#
#          X_train[i + "_sqrt"] = np.sqrt(X_train[i + "_log"])
#          X_test[i + "_sqrt"] = np.sqrt(X_test[i + "_log"])
#
#          X_train = X_train.drop(i + "_log", axis=1)
#          X_test = X_test.drop(i + "_log", axis=1)
#          logger.info("=======================Cube Root Transformation=======================")
#
#          X_train[i + "_cube"] = np.cbrt(X_train[i + "_sqrt"])
#          X_test[i + "_cube"] = np.cbrt(X_test[i + "_sqrt"])
#
#          X_train = X_train.drop(i + "_sqrt", axis=1)
#          X_test = X_test.drop(i + "_sqrt", axis=1)
#          logger.info(f"==========================================EXPONENTIAL===================================")
#          elif method == "exponential":
#
#          logger.info(f"{i} -> Exponential Transformation selected")
#
#          X_train[i] = np.exp(X_train[i])
#          X_test[i] = np.exp(X_test[i])
#
#          logger.info(f"============================Yeo-Johnson Transformation===================================")
#          for i in X_train.columns:
#              X_train[i + "_yeo"], lam_value = yeojohnson(X_train[i])
#              X_test[i + "_yeo"], lam_value = yeojohnson(X_test[i])
#              X_train = X_train.drop([i], axis=1)
#              X_test = X_test.drop([i], axis=1)
#              # Apply trimming
#              iqr = X_train[i + "_yeo"].quantile(0.75) - X_train[i + "_yeo"].quantile(0.25)
#              upper_limit = X_train[i + "_yeo"].quantile(0.75) + (1.5 * iqr)
#              lower_limit = X_train[i + "_yeo"].quantile(0.25) - (1.5 * iqr)
#              X_train[i + "_yeo_trim"] = np.where(X_train[i + "_yeo"] > upper_limit, upper_limit,
#                                                  np.where(X_train[i + "_yeo"] < lower_limit, lower_limit,
#                                                           X_train[i + "_yeo"]))
#              X_test[i + "_yeo_trim"] = np.where(X_test[i + "_yeo"] > upper_limit, upper_limit,
#                                                 np.where(X_test[i + "_yeo"] < lower_limit, lower_limit,
#                                                          X_test[i + "_yeo"]))
#
#              # Drop intermediate column
#              X_train = X_train.drop(i + "_yeo", axis=1)
#              X_test = X_test.drop(i + "_yeo", axis=1)
#
#              logger.info(f"=================================== Mean ± 3 Standard Deviation ===============================")
#              upper_limit = X_train[i + "_yeo_trim"].mean() + 3 * X_train[i + "_yeo_trim"].std()
#              lower_limit = X_train[i + "_yeo_trim"].mean() - 3 * X_train[i + "_yeo_trim"].std()
#
#              X_train[i + "_std"] = np.where(X_train[i + "_yeo_trim"] > upper_limit,
#              upper_limit,
#              np.where(
#              X_train[i + "_yeo_trim"] < lower_limit,
#              lower_limit,
#              X_train[i + "_yeo_trim"]))
#
#              X_test[i + "_std"] = np.where(
#              X_test[i + "_yeo_trim"] > upper_limit,
#              upper_limit,
#              np.where( X_test[i + "_yeo_trim"] < lower_limit, lower_limit,X_test[i + "_yeo_trim"]) )
#
#              # Drop previous column
#              X_train = X_train.drop(i + "_yeo_trim", axis=1)
#              X_test = X_test.drop(i + "_yeo_trim", axis=1)
#              logger.info(f"======================= Outlier Handling =======================")
#              best_outlier_technique = "isolation_forest"
#
#              logger.info(
#                  f"BEST OUTLIER TECHNIQUE : {best_outlier_technique}"
#              )
#
#              if best_outlier_technique == "isolation_forest":
#                  logger.info("=======================Isolation Forest=======================")
#
#                  iso = IsolationForest(contamination=0.05, random_state=42)
#
#                  outlier = iso.fit_predict(X_train[[i + "_zscore"]])
#                  X_train = X_train[outlier == 1]
#              # logger.info(f"==================== 5th & 95th Percentile ============================")
#              # upper_limit = X_train[i + "_std"].quantile(0.95)
#              # lower_limit = X_train[i + "_std"].quantile(0.05)
#              #
#              # X_train[i + "_final"] = np.where(X_train[i + "_std"] > upper_limit, upper_limit, np.where(
#              # X_train[i + "_std"] < lower_limit,lower_limit,X_train[i + "_std"]))
#              #
#              # X_test[i + "_final"] = np.where(
#              # X_test[i + "_std"] > upper_limit, upper_limit,
#              # np.where(X_test[i + "_std"] < lower_limit,
#              # lower_limit, X_test[i + "_std"]))
#              #
#              # logger.info(f"===============================Drop previous column ==================================")
#              # X_train = X_train.drop(i + "_std", axis=1)
#              # X_test = X_test.drop(i + "_std", axis=1)
#              # logger.info(f"=====Train Dataset After Logic ======")
#              # logger.info(f"{X_train.shape} : \n : {X_train.columns}")
#              # logger.info(f"=====Test Dataset After Logic======")
#              # logger.info(f"{X_test.shape} : \n : {X_test.columns}")
#
#
#
#
#
#          logger.info("=======================Z-Score Technique=======================")
#
#          mean = X_train[i + "_cube"].mean()
#          std = X_train[i + "_cube"].std()
#
#          upper = mean + 3 * std
#          lower = mean - 3 * std
#
#          X_train[i + "_zscore"] = np.where(
#              X_train[i + "_cube"] > upper,
#              upper,
#              np.where(
#                  X_train[i + "_cube"] < lower,
#                  lower,
#                  X_train[i + "_cube"]
#              )
#          )
#
#          X_test[i + "_zscore"] = np.where(
#              X_test[i + "_cube"] > upper,
#              upper,
#              np.where(
#                  X_test[i + "_cube"] < lower,
#                  lower,
#                  X_test[i + "_cube"]
#              )
#          )
#
#          X_train = X_train.drop(i + "_cube", axis=1)
#          X_test = X_test.drop(i + "_cube", axis=1)
#
#
#
#          logger.info("=======================Square Root Transformation=======================")
#
#          X_train[i + "_sqrt"] = np.sqrt(X_train[i + "_log"])
#          X_test[i + "_sqrt"] = np.sqrt(X_test[i + "_log"])
#
#          for col in X_train.columns:
#
#              method = best_transformations.get(col, "original")
#
#              if method == "log":
#                  X_train[col] = np.log1p(X_train[col])
#                  X_test[col] = np.log1p(X_test[col])
#
#              elif method == "sqrt":
#                  X_train[col] = np.sqrt(X_train[col])
#                  X_test[col] = np.sqrt(X_test[col])
#
#              elif method == "cube_root":
#                  X_train[col] = np.cbrt(X_train[col])
#                  X_test[col] = np.cbrt(X_test[col])
#
#              elif method == "yeojohnson":
#                  X_train[col], lambda_value = yeojohnson(X_train[col])
#                  X_test[col], _ = yeojohnson(X_test[col])
#
#              elif method == "original":
#
#          return X_train, X_test
