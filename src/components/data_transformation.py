import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join(
        "artifacts", "preprocessor.pkl"
    )


class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        try:
            numerical_columns = [
                "writing_score",
                "reading_score",
            ]

            categorical_columns = [
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course",
            ]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "one_hot_encoder",
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                    ("scaler", StandardScaler(with_mean=False)),
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_columns),
                    ("cat_pipeline", cat_pipeline, categorical_columns),
                ],
                sparse_threshold=0,
            )

            logging.info("Preprocessing pipelines created")

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Read train and test data completed")

            target_column_name = "math_score"

            input_feature_train_df = train_df.drop(
                columns=[target_column_name]
            )
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(
                columns=[target_column_name]
            )
            target_feature_test_df = test_df[target_column_name]

            logging.info("Obtaining preprocessing object")
            preprocessor_obj = self.get_data_transformer_object()

            logging.info("Fitting preprocessing on training data")
            input_feature_train_arr = preprocessor_obj.fit_transform(
                input_feature_train_df
            )

            logging.info("Transforming test data")
            input_feature_test_arr = preprocessor_obj.transform(
                input_feature_test_df
            )

            train_arr = np.c_[
                input_feature_train_arr,
                target_feature_train_df.to_numpy(),
            ]

            test_arr = np.c_[
                input_feature_test_arr,
                target_feature_test_df.to_numpy(),
            ]

            preprocessor_path = (
                self.data_transformation_config.preprocessor_obj_file_path
            )

            os.makedirs(
                os.path.dirname(preprocessor_path),
                exist_ok=True,
            )

            save_object(
                file_path=preprocessor_path,
                obj=preprocessor_obj,
            )

            logging.info("Saved preprocessing object")

            return train_arr, test_arr, preprocessor_path

        except Exception as e:
            raise CustomException(e, sys) 