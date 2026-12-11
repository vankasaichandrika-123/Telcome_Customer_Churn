import matplotlib.pyplot as plt
import sys
import os
from log_code import setup_logging
logger = setup_logging("all_models")
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler  # z_score = (x - mean) / std
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report



def knn(X_train, y_train, X_test, y_test):
  global knn_reg
  knn_reg = KNeighborsClassifier(n_neighbors=5)
  knn_reg.fit(X_train, y_train)
  global knn_predictions
  knn_predictions = knn_reg.predict(X_test)
  logger.info(f"KNN Test Accuracy \n :{accuracy_score(y_test, knn_predictions)}")
  logger.info(f"KNN Confusion Matrix \n :{confusion_matrix(y_test, knn_predictions)}")
  logger.info(f"KNN Classification report \n :{classification_report(y_test, knn_predictions)}")


def nb(X_train, y_train, X_test, y_test):
  global nb_reg
  nb_reg = GaussianNB()
  nb_reg.fit(X_train, y_train)
  global nb_predictions
  nb_predictions = nb_reg.predict(X_test)
  logger.info(f"Naive Bayes Test Accuracy \n :{accuracy_score(y_test, nb_predictions)}")
  logger.info(f"Naive Bayes Confusion Matrix \n :{confusion_matrix(y_test, nb_predictions)}")
  logger.info(f"Naive Bayes Classification report \n :{classification_report(y_test, nb_predictions)}")


def lr(X_train, y_train, X_test, y_test):
  global lr_reg
  lr_reg = LogisticRegression(max_iter=1000, random_state=42)
  lr_reg.fit(X_train, y_train)
  global lr_predictions
  lr_predictions = lr_reg.predict(X_test)
  logger.info(f"LogisticRegression Test Accuracy \n :{accuracy_score(y_test, lr_predictions)}")
  logger.info(f"LogisticRegression Confusion Matrix \n :{confusion_matrix(y_test, lr_predictions)}")
  logger.info(f"LogisticRegression Classification report \n :{classification_report(y_test, lr_predictions)}")


def dt(X_train,y_train,X_test,y_test):
  global dt_reg
  dt_reg = DecisionTreeClassifier(criterion="entropy")
  dt_reg.fit(X_train,y_train)
  global dt_predictions
  dt_predictions = dt_reg.predict(X_test)
  logger.info(f"Decision Tree Test Accuracy \n : {accuracy_score(y_test , dt_predictions)}")
  logger.info(f"Decision Tree Confusion Matrix \n : {confusion_matrix(y_test,dt_predictions)}")
  logger.info(f"Decision Tree Classification report \n : {classification_report(y_test,dt_predictions)}")



def rf(X_train,y_train,X_test, y_test):
    global rf_reg
    rf_reg= RandomForestClassifier( criterion="entropy", n_estimators=200, max_depth=10,random_state=42)
    rf_reg.fit(X_train, y_train)
    global rf_predictions
    rf_predictions = rf_reg.predict(X_test)
    logger.info(f"Random Forest Test Accuracy \n :{accuracy_score(y_test , rf_predictions)}")
    logger.info(f"Random Forest Confusion Matrix \n :{confusion_matrix(y_test, rf_predictions)}")
    logger.info(f"Random Forest Classification report \n :{classification_report(y_test, rf_predictions)}")


def ada(X_train, y_train, X_test, y_test):
  t = LogisticRegression(max_iter=1000,random_state=42,solver="liblinear")
  global ada_reg
  ada_reg = AdaBoostClassifier(estimator=t, n_estimators=50, random_state=42)
  ada_reg.fit(X_train, y_train)
  global ada_predictions
  ada_predictions = ada_reg.predict(X_test)
  logger.info(f"Ada Boost Test Accuracy \n :{accuracy_score(y_test, ada_predictions)}")
  logger.info(f"AdaBoost Confusion Matrix \n :{confusion_matrix(y_test, ada_predictions)}")
  logger.info(f"AdaBoost Classification report \n :{classification_report(y_test, ada_predictions)}")


def gb(X_train, y_train, X_test, y_test):
  global gb_reg
  gb_reg = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,random_state=42)
  gb_reg.fit(X_train, y_train)
  global gb_predictions
  gb_predictions = gb_reg.predict(X_test)
  logger.info(f"GradientBoosting Test Accuracy \n :{accuracy_score(y_test, gb_predictions)}")
  logger.info(f"GradientBoosting Confusion Matrix \n :{confusion_matrix(y_test, gb_predictions)}")
  logger.info(f"GradientBoosting Classification report \n :{classification_report(y_test, gb_predictions)}")

def xgb(X_train, y_train, X_test, y_test):
    global xgb_reg
    xgb_reg = XGBClassifier(n_estimators=200,learning_rate=0.05,max_depth=4,eval_metric="logloss",random_state=42)
    xgb_reg.fit(X_train, y_train)
    global xgb_predictions
    xgb_predictions = xgb_reg.predict(X_test)
    logger.info(f"XGB Classifier Test Accuracy \n :{accuracy_score(y_test, xgb_predictions)}")
    logger.info(f"XGB Classifier Confusion Matrix \n :{confusion_matrix(y_test, xgb_predictions)}")
    logger.info(f"XGB Classifier Classification report \n :{classification_report(y_test, xgb_predictions)}")


def svm(X_train, y_train, X_test, y_test):
  global svc_reg
  svc_reg = SVC( kernel='rbf', probability=True,random_state=42)
  svc_reg.fit(X_train, y_train)
  global svc_predictions
  svc_predictions = svc_reg.predict(X_test)
  logger.info(f"SVM Test Accuracy \n :{accuracy_score(y_test, svc_predictions)}")
  logger.info(f"SVM Confusion Matrix \n :{confusion_matrix(y_test, svc_predictions)}")
  logger.info(f"SVM Classification report \n :{classification_report(y_test, svc_predictions)}")


def common(X_train,y_train,X_test,y_test):
  logger.info("============KNN==========")
  knn(X_train,y_train,X_test,y_test)
  logger.info("============Naive Bayes==========")
  nb(X_train,y_train,X_test,y_test)
  logger.info("============Logistic Regression==========")
  lr(X_train,y_train,X_test,y_test)
  logger.info("============Decision Tree==========")
  dt(X_train,y_train,X_test,y_test)
  logger.info("============Random Forest==========")
  rf(X_train,y_train,X_test,y_test)
  logger.info("============Ada boost==========")
  ada(X_train,y_train,X_test,y_test)
  logger.info("============Gradient Boosting==========")
  gb(X_train,y_train,X_test,y_test)
  logger.info("============XGB Classifier==========")
  xgb(X_train, y_train, X_test, y_test)
  logger.info("============  SVM ==================")
  svm(X_train, y_train, X_test, y_test)

#  AUC and ROC

  #knn_fpr, knn_tpr, knn_threshold =  roc_curve(y_test, knn_reg.predict_proba(X_test)[:, 1])
  #nb_fpr, nb_tpr, nb_threshold = roc_curve(y_test, nb_reg.predict_proba(X_test)[:, 1])
  #lr_fpr, lr_tpr, lr_threshold = roc_curve(y_test, lr_reg.predict_proba(X_test)[:, 1])
  #dt_fpr, dt_tpr, dt_threshold = roc_curve(y_test, dt_reg.predict_proba(X_test)[:, 1])
  #rf_fpr, rf_tpr, rf_threshold = roc_curve(y_test, rf_reg.predict_proba(X_test)[:, 1])
  #ada_fpr, ada_tpr, ada_threshold = roc_curve(y_test, ada_reg.predict_proba(X_test)[:, 1])
  #gb_fpr, gb_tpr, gb_threshold = roc_curve(y_test, gb_reg.predict_proba(X_test)[:, 1])
  #xgb_fpr, xgb_tpr, xgb_threshold = roc_curve(y_test, xgb_reg.predict_proba(X_test)[:, 1])
  #svm_fpr, svm_tpr, svm_threshold = roc_curve(y_test, svc_reg.predict_proba(X_test)[:, 1])

  from sklearn.metrics import roc_curve, roc_auc_score
  import matplotlib.pyplot as plt
  import os

  from sklearn.metrics import roc_curve, roc_auc_score

  # KNN
  knn_probability = knn_reg.predict_proba(X_test)[:, 1]
  knn_fpr, knn_tpr, _ = roc_curve(y_test, knn_probability)

  # Naive Bayes
  nb_probability = nb_reg.predict_proba(X_test)[:, 1]
  nb_fpr, nb_tpr, _ = roc_curve(y_test, nb_probability)

  # Logistic Regression
  lr_probability = lr_reg.predict_proba(X_test)[:, 1]
  lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probability)

  # Decision Tree
  dt_probability = dt_reg.predict_proba(X_test)[:, 1]
  dt_fpr, dt_tpr, _ = roc_curve(y_test, dt_probability)

  # Random Forest
  rf_probability = rf_reg.predict_proba(X_test)[:, 1]
  rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probability)

  # AdaBoost
  ada_probability = ada_reg.predict_proba(X_test)[:, 1]
  ada_fpr, ada_tpr, _ = roc_curve(y_test, ada_probability)

  # Gradient Boosting
  gb_probability = gb_reg.predict_proba(X_test)[:, 1]
  gb_fpr, gb_tpr, _ = roc_curve(y_test, gb_probability)

  # XGBoost
  xgb_probability = xgb_reg.predict_proba(X_test)[:, 1]
  xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_probability)

  # SVM
  svm_score = svc_reg.decision_function(X_test)
  svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_score)

  # ================= AUC Scores =================
  knn_auc = roc_auc_score(y_test, knn_probability)
  nb_auc = roc_auc_score(y_test, nb_probability)
  lr_auc = roc_auc_score(y_test, lr_probability)
  dt_auc = roc_auc_score(y_test, dt_probability)
  rf_auc = roc_auc_score(y_test, rf_probability)
  ada_auc = roc_auc_score(y_test, ada_probability)
  gb_auc = roc_auc_score(y_test, gb_probability)
  xgb_auc = roc_auc_score(y_test, xgb_probability)

  # SVM
  svm_score = svc_reg.decision_function(X_test)
  svm_auc = roc_auc_score(y_test, svm_score)

  # ================= Plot =================
  plt.figure(figsize=(10, 8))

  plt.plot(knn_fpr, knn_tpr, label=f"KNN (AUC={knn_auc:.3f})")
  plt.plot(nb_fpr, nb_tpr, label=f"Naive Bayes (AUC={nb_auc:.3f})")
  plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC={lr_auc:.3f})")
  plt.plot(dt_fpr, dt_tpr, label=f"Decision Tree (AUC={dt_auc:.3f})")
  plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC={rf_auc:.3f})")
  plt.plot(ada_fpr, ada_tpr, label=f"AdaBoost (AUC={ada_auc:.3f})")
  plt.plot(gb_fpr, gb_tpr, label=f"Gradient Boosting (AUC={gb_auc:.3f})")
  plt.plot(xgb_fpr, xgb_tpr, label=f"XGBoost (AUC={xgb_auc:.3f})")
  plt.plot(svm_fpr, svm_tpr, label=f"SVM (AUC={svm_auc:.3f})")

  plt.plot([0, 1], [0, 1], 'k--')

  plt.xlabel("False Positive Rate")
  plt.ylabel("True Positive Rate")
  plt.title("ROC Curve Comparison")
  plt.legend(loc="lower right")
  plt.grid(True)

  os.makedirs("plots", exist_ok=True)
  plt.savefig("plots/roc_curve.png", dpi=300, bbox_inches="tight")
  plt.close()

  logger.info("ROC Curve Saved Successfully")

def feature_scaling(X_train, y_train, X_test, y_test):
  try:

    logger.info("================ FEATURE SCALING =================")

    logger.info(f"Train Shape Before Scaling : {X_train.shape}")
    logger.info(f"Test Shape Before Scaling  : {X_test.shape}")

    # ALIGN TRAIN AND TEST COLUMNS

    logger.info("================ ALIGN TRAIN AND TEST COLUMNS ================")

    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    logger.info(f"Train Columns : {list(X_train.columns)}")
    logger.info(f"Test Columns : {list(X_test.columns)}")
    logger.info(f"Train Shape After Alignment : {X_train.shape}")
    logger.info(f"Test Shape After Alignment : {X_test.shape}")

    # CHECK NaN

    logger.info(f"Train NaN :\n{X_train.isnull().sum()}")
    logger.info(f"Test NaN :\n{X_test.isnull().sum()}")

    # STANDARD SCALER

    sc = StandardScaler()
    sc.fit(X_train)
    X_train_scaled = sc.transform(X_train)
    X_test_scaled = sc.transform(X_test)
    logger.info(f"Scaled Train Shape : {X_train_scaled.shape}")
    logger.info(f"Scaled Test Shape : {X_test_scaled.shape}")

    # SAVE SCALER


    with open("StandardScaler.pkl", "wb") as f:
      pickle.dump(sc, f)


    # RUN MODELS
    common(X_train_scaled, y_train,  X_test_scaled, y_test)


    # ================= Final Model =================
    logger.info("=========================== Best Model : GradientBoosting ===========================")
    gb_reg = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,random_state=42)
    gb_reg.fit(X_train, y_train)
    best_model_predictions = gb_reg.predict(X_test)
    logger.info(f"GradientBoosting Test Accuracy \n :{accuracy_score(y_test, gb_predictions)}")
    logger.info(f"GradientBoosting Confusion Matrix \n :{confusion_matrix(y_test, gb_predictions)}")
    logger.info(f"GradientBoosting Classification report \n :{classification_report(y_test, gb_predictions)}")

    with open("Customer_Churn_Model.pkl", "wb") as f:
      pickle.dump(gb_reg, f)

    logger.info("Customer_Churn_Model.pkl Saved Successfully")


  except Exception as e:
        error_lineno, error_type, error_message = sys.exc_info()
        logger.info(f"Error in line no : {error_lineno.tb_lineno} due to : {error_type} : reason : {error_message}")





