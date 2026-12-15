from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml.feature_engineering import add_features

DROP = ["Id", "SalePrice", "YrSold", "MoSold", "SaleType", "SaleCondition", "MiscVal", "PoolArea",
        "Fence", "MiscFeature", "GarageYrBlt", "GarageFinish", "GarageQual", "GarageCond"]
def prepare_frame(X):
    X = add_features(X)
    return X.drop(columns=[c for c in DROP if c in X.columns], errors="ignore")

def make_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)], remainder="drop")
