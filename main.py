'''Pipeline Execution Orchestrator
Customer Churn Prediction Project'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import random
import sys
import warnings
import logging

from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from log_code import setup_logging

from random_sample import missing_value_handle
from vart_outlier import transformation_outlier
from feature_selections import column_selection
from one_hot_encoding import one_hot_encoding
from ordinal_encoding import ordinal_encoding
from all_models import feature_scaling
warnings.filterwarnings("ignore")

logger = setup_logging("main")


class  TELECOM_CUSTOMER_CHURN_PREDICTION:
    def __init__(self , path):
        try:
             self.path= path
             self.df=pd.read_csv(self.path)
             logger.info(f"Total DataSet Size Was :{self.df.shape}")
             self.df.drop(['customerID'], axis=1, inplace=True)
             #self.df.drop(['Unnamed: 0'], axis=1, inplace=True)
             logger.info(f"Checking Null values :\n {self.df.isnull().sum()}")

             self.df['TotalCharges']=pd.to_numeric(self.df['TotalCharges'], errors='coerce')
             logger.info(f" after TotalCharges numeric Conversion :\n {self.df.shape}")
             #self.df.dropna(subset=['TotalCharges'], inplace=True)

             logger.info(f"Dataset Shape after TotalCharges Cleaning : {self.df.shape}")
             # Fix Random Seed
             rng = np.random.default_rng(42)

             self.df['SIM_Provider']=rng.choice(['Airtel' , 'BSNL', 'JIO' , 'Vodafone'] , size=len(self.df))
             logger.info(f" after Checking SIM_Provider Columns :\n {self.df.isnull().sum()}:")
             logger.info(f"========SIM_Provider Column Added Successfully==========================")
             self.df['Churn'] = self.df['Churn'].map({'No': 0, 'Yes': 1}).astype(int)
             logger.info(f"Dataset Columns Names :\n {self.df.columns}")
             logger.info(f"Target Values : {self.df['Churn'].unique()}")
             self.X = self.df.drop('Churn', axis=1)  # Independent
             self.y = self.df['Churn']  # Dependent
             logger.info(f"Independent Columns :{len(self.X.columns)} :\n :{self.X.columns}")
             self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, test_size = 0.2, random_state = 42, stratify=self.y)
             logger.info(f"Train Dataset Size : \n  :{self.X_train.shape} :\n :{self.y_train.shape}")
             logger.info(f"Test Dataset Size : \n  :{self.X_test.shape} :\n :{self.y_test.shape}")


        except Exception as e:
           error_lineno,error_type,error_message = sys.exc_info()
           logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")

    def handling_missing_values(self):
        try:
           logger.info(f"Before Function Train_data : \n : {self.X_train.isnull().sum()}")
           logger.info(f"Before Function Test_data  :\n  : {self.X_test.isnull().sum()}")
           self.X_train,self.X_test = missing_value_handle(self.X_train,self.X_test)
           logger.info(f"After Function Train_data : \n : {self.X_train.isnull().sum()}")
           logger.info(f"After Function  Test_data : \n : {self.X_test.isnull().sum()}")


        except Exception as e:
           error_lineno, error_type, error_message = sys.exc_info()
           logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")

    def data_separation(self):
        try:
            self.X_train_numerical = self.X_train.select_dtypes(exclude=['object'])
            self.X_train_categorical = self.X_train.select_dtypes(include=['object'])
            self.X_test_numerical = self.X_test.select_dtypes(exclude=['object'])
            self.X_test_categorical = self.X_test.select_dtypes(include=['object'])
            logger.info(f"=================Train Data Details==============================")
            logger.info(f"Train Numerical columns : {len(self.X_train_numerical.columns)} : \n  : {self.X_train_numerical.columns}")
            logger.info(f"Train Categorical columns :{len(self.X_train_categorical.columns)} : \n  : {self.X_train_categorical.columns}")
            logger.info(f"=================Test Data Details==============================")
            logger.info(f"Test Numerical columns : {len(self.X_test_numerical.columns)} : \n  : {self.X_test_numerical.columns}")
            logger.info( f"Test Categorical columns :{len(self.X_test_categorical.columns)} : \n  : {self.X_test_categorical.columns}")

        except Exception as e:
           error_lineno, error_type, error_message = sys.exc_info()
           logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")


    def var_outlier(self):
        try:
            logger.info(f"=====Train Dataset======")
            logger.info(f"{self.X_train_numerical.shape} : \n : {self.X_train_numerical.columns}")
            logger.info(f"=====Test Dataset======")
            logger.info(f"{self.X_test_numerical.shape} : \n : {self.X_test_numerical.columns}")
            self.X_train_numerical, self.X_test_numerical= transformation_outlier(self.X_train_numerical, self.X_test_numerical)
            logger.info(f"=====Train Dataset Variance Transformation  Outlier ======")
            logger.info(f"{self.X_train_numerical.shape} : \n : {self.X_train_numerical.columns} : \n : {self.X_train_numerical.isnull().sum()}")
            logger.info(f"=====Test Dataset Variance Transformation Outlier ======")
            logger.info( f"{self.X_test_numerical.shape} : \n : {self.X_test_numerical.columns} : \n : {self.X_test_numerical.isnull().sum()}")

            # ALIGN ALL TRAINING DATA AFTER OUTLIER REMOVAL

            logger.info("================ ALIGN TRAIN DATA AFTER OUTLIER =================")

            common_index = self.X_train_numerical.index
            self.X_train_categorical = self.X_train_categorical.loc[common_index]
            self.y_train = self.y_train.loc[common_index]

            logger.info(f"Numerical Train Shape : {self.X_train_numerical.shape}")

            logger.info(f"Categorical Train Shape : {self.X_train_categorical.shape}")

            logger.info(f"y_train Shape : {self.y_train.shape}")
        except Exception as e:
           error_lineno, error_type, error_message = sys.exc_info()
           logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")

    def feature_section(self):
        try:
            logger.info("================ Feature Selection Started ================ \n \n ")
            logger.info(f"Before going to Feature Selection :\n : {self.X_train_numerical.columns} : \n : {self.X_train_numerical.shape}")
            logger.info(f"Before going to Feature Selection :\n : {self.X_test_numerical.columns} : \n : {self.X_test_numerical.shape}")
            self.X_train_numerical, self.X_test_numerical = column_selection(self.X_train_numerical,self.X_test_numerical , self.y_train, self.y_test)

            logger.info(f"After Feature Selection Train : "  f"{self.X_train_numerical.shape}")
            logger.info( f"After Feature Selection Test : " f"{self.X_test_numerical.shape}")
            logger.info(f"Selected Numerical Columns : "  f"{list(self.X_train_numerical.columns)}")

            # CREATE FINAL TRAINING DATA
            self.final_training_data = pd.concat([self.X_train_numerical.reset_index(drop=True),self.X_train_categorical.reset_index(drop=True)],axis=1)
            # CREATE FINAL TESTING DATA
            self.final_testing_data = pd.concat([self.X_test_numerical.reset_index(drop=True), self.X_test_categorical.reset_index(drop=True) ],axis=1)


            # FINAL LOGS
            logger.info(f"Final Training Dataset : " f"{self.final_training_data.shape}" )
            logger.info(f"Final Testing Dataset : " f"{self.final_testing_data.shape}")

            # FEATURE SELECTION COMPLETED

            logger.info("================ Feature Selection Completed ================ \n \n")

        except Exception as e:
            error_lineno, error_type, error_message = sys.exc_info()
            logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")


    def categorical_to_numerical(self):
        try:
            logger.info("=========== Categorical OneHot Encoding Started ===========")
            logger.info(f"Before Train Shape  : {self.X_train_categorical.columns} : {self.X_train_categorical.isnull().sum()} :")
            logger.info(f"Before Test Shape   :  {self.X_test_categorical.columns} : {self.X_test_categorical.isnull().sum()} :")
              #OneHotEncoding on Gender and Regin column
            one_hot_encoder = OneHotEncoder(drop='first')
            logger.info(f"Categorical columns before encoding: " f"{list(self.X_train_categorical.columns)}" )
            one_hot_encoder.fit(self.X_train_categorical[['gender', 'Partner']])

            result_1 = one_hot_encoder.transform(self.X_train_categorical[['gender', 'Partner']]).toarray()
            result_2 = one_hot_encoder.transform(self.X_test_categorical[['gender', 'Partner']]).toarray()

            t1 =pd.DataFrame(data = result_1, columns = one_hot_encoder.get_feature_names_out())
            t2 =pd.DataFrame(data = result_2, columns = one_hot_encoder.get_feature_names_out())

            self.X_train_categorical.reset_index(drop = True, inplace = True)
            self.X_test_categorical.reset_index(drop = True, inplace = True)

            t1.reset_index(drop = True, inplace = True)
            t2.reset_index(drop = True, inplace = True)

            self.X_train_categorical =pd.concat([self.X_train_categorical, t1], axis = 1)
            self.X_test_categorical =pd.concat([self.X_test_categorical, t2], axis = 1)

            self.X_train_categorical=self.X_train_categorical.drop(['gender', 'Partner'], axis = 1)
            self.X_test_categorical=self.X_test_categorical.drop(['gender', 'Partner'], axis = 1)

            logger.info(f"After Train Shape  : {self.X_train_categorical.columns} : {self.X_train_categorical.isnull().sum()} :")
            logger.info(f"After Test Shape  : {self.X_test_categorical.columns} : {self.X_test_categorical.isnull().sum()} :")

            logger.info("=========== Categorical Ordinal Encoding Started ===========")
            ordinal_encoder = OrdinalEncoder()

            ordinal_encoder.fit(self.X_train_categorical[['Dependents', 'PhoneService', 'MultipleLines']])
            result_3=ordinal_encoder.transform(self.X_train_categorical[['Dependents', 'PhoneService', 'MultipleLines']])
            result_4=ordinal_encoder.transform(self.X_test_categorical[['Dependents', 'PhoneService', 'MultipleLines']])

            p1=pd.DataFrame(data = result_3, columns = ordinal_encoder.get_feature_names_out()+"-res")
            p2=pd.DataFrame(data = result_4, columns = ordinal_encoder.get_feature_names_out())

            self.X_train_categorical.reset_index(drop=True, inplace=True)
            self.X_test_categorical.reset_index(drop=True, inplace=True)

            p1.reset_index(drop=True, inplace=True)
            p2.reset_index(drop=True, inplace=True)


            # ================= Remaining Categorical Columns =================

            self.X_train_categorical = pd.concat([self.X_train_categorical, p1], axis=1)
            self.X_test_categorical = pd.concat([self.X_test_categorical, p2], axis=1)

            # Drop Ordinal Encoded Original Columns
            self.X_train_categorical = self.X_train_categorical.drop(['Dependents', 'PhoneService', 'MultipleLines'], axis=1)

            self.X_test_categorical = self.X_test_categorical.drop(['Dependents', 'PhoneService', 'MultipleLines'], axis=1)

            # Remaining Object Columns
            remaining_cols = self.X_train_categorical.select_dtypes(include=['object']).columns

            logger.info(f"Remaining Object Columns : {remaining_cols}")

            if len(remaining_cols) > 0:
                encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')

                encoder.fit(self.X_train_categorical[remaining_cols])

                train_encoded = pd.DataFrame(
                    encoder.transform(self.X_train_categorical[remaining_cols]),
                    columns=encoder.get_feature_names_out(remaining_cols))

                test_encoded = pd.DataFrame(
                    encoder.transform(self.X_test_categorical[remaining_cols]),
                    columns=encoder.get_feature_names_out(remaining_cols))

                train_encoded.reset_index(drop=True, inplace=True)
                test_encoded.reset_index(drop=True, inplace=True)

                self.X_train_categorical.reset_index(drop=True, inplace=True)
                self.X_test_categorical.reset_index(drop=True, inplace=True)

                self.X_train_categorical = pd.concat([self.X_train_categorical.drop(columns=remaining_cols), train_encoded], axis=1)

                self.X_test_categorical = pd.concat([self.X_test_categorical.drop(columns=remaining_cols), test_encoded], axis=1)

            logger.info(f"After Encoding Remaining Columns : {self.X_train_categorical.shape}")
            logger.info(f"After Encoding Remaining Columns : {self.X_test_categorical.shape}")


            logger.info(f"After Ordinal Encoding  : {self.X_train_categorical.columns} : {self.X_train_categorical.isnull().sum()} :")
            logger.info(f"After Ordinal Encoding  : {self.X_test_categorical.columns} : {self.X_test_categorical.isnull().sum()} :")

            self.X_train_numerical.reset_index(drop=True, inplace=True)
            self.X_train_categorical.reset_index(drop=True, inplace=True)

            self.X_test_numerical.reset_index(drop=True, inplace=True)
            self.X_test_categorical.reset_index(drop=True, inplace=True)

            self.final_training_data = pd.concat([self.X_train_numerical, self.X_train_categorical],axis=1)
            self.final_testing_data = pd.concat([self.X_test_numerical, self.X_test_categorical], axis=1)
            logger.info( f'final training dataset : {self.final_training_data.shape} :\n {self.final_training_data.columns} : \n {self.final_training_data.isnull().sum()}')
            logger.info(f'final testing dataset : {self.final_testing_data.shape} :\n {self.final_testing_data.columns} : \n {self.final_testing_data.isnull().sum()}')

        except Exception as e:
            error_lineno, error_type, error_message = sys.exc_info()
            logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")



    def data_balancing(self):
        try:
            logger.info("=================Checking Data Balancing=============")
            logger.info(f"Number of Rows for : {1} : Yes : {sum(self.y_train == 1)}")
            logger.info(f"Number of Rows for : {0} : No : {sum(self.y_train == 0)}")

            logger.info("SMOTE Disabled - Using Original Training Data")
            logger.info(f"After Balancing X_train : {self.final_training_data.shape}")
            logger.info(f"After Balancing y_train : {self.y_train.shape}")

            # CHECK NaN BEFORE SCALING
            logger.info("================= NaN Check Before Scaling =============")
            logger.info(f"Training NaN:\n" f"{self.final_training_data.isnull().sum()}")
            logger.info(f"Testing NaN:\n" f"{self.final_testing_data.isnull().sum()}")
            feature_scaling(self.final_training_data, self.y_train, self.final_testing_data, self.y_test)

        except Exception as e:
            error_lineno, error_type, error_message = sys.exc_info()
            logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} :reason : {error_message}")


if __name__ == "__main__":
      object = TELECOM_CUSTOMER_CHURN_PREDICTION("Telco-Customer-Churn.csv")
      object.handling_missing_values()
      object.data_separation()
      object.var_outlier()
      object.feature_section()
      object.categorical_to_numerical()
      object.data_balancing()