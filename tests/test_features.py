import pandas as pd
from ml.feature_engineering import add_features
def test_feature_engineering():
    x=add_features(pd.DataFrame({"TotalBsmtSF":[500],"1stFlrSF":[800],"2ndFlrSF":[300],"FullBath":[2],"HalfBath":[1],"YearBuilt":[2000],"YrSold":[2010]}))
    assert x.loc[0,"TotalSF"]==1600
    assert x.loc[0,"TotalBathrooms"]==2.5
    assert x.loc[0,"HouseAge"]==10
