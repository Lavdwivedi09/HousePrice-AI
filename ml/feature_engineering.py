import pandas as pd

def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    X = frame.copy()
    def col(name, default=0):
        return pd.to_numeric(X[name], errors="coerce") if name in X else pd.Series(default, index=X.index, dtype="float64")
    X["TotalSF"] = col("TotalBsmtSF").fillna(0) + col("1stFlrSF").fillna(0) + col("2ndFlrSF").fillna(0)
    X["TotalBathrooms"] = col("FullBath").fillna(0) + 0.5 * col("HalfBath").fillna(0) + col("BsmtFullBath").fillna(0) + 0.5 * col("BsmtHalfBath").fillna(0)
    X["HouseAge"] = (col("YrSold", 2010) - col("YearBuilt")).clip(lower=0)
    X["YearsSinceRemodel"] = (col("YrSold", 2010) - col("YearRemodAdd")).clip(lower=0)
    X["GarageCapacity"] = col("GarageCars").fillna(0)
    X["TotalPorchSF"] = col("OpenPorchSF").fillna(0) + col("EnclosedPorch").fillna(0) + col("3SsnPorch").fillna(0) + col("ScreenPorch").fillna(0)
    return X
