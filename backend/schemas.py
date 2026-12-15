from pydantic import BaseModel, Field, ConfigDict
class HouseInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    MSSubClass:int=Field(60,ge=20,le=190)
    MSZoning:str="RL"
    LotArea:int=Field(9000,ge=500,le=200000)
    Neighborhood:str="NAmes"
    BldgType:str="1Fam"
    HouseStyle:str="2Story"
    OverallQual:int=Field(6,ge=1,le=10)
    OverallCond:int=Field(5,ge=1,le=10)
    YearBuilt:int=Field(2000,ge=1870,le=2026)
    YearRemodAdd:int=Field(2000,ge=1870,le=2026)
    Exterior1st:str="VinylSd"
    ExterQual:str="TA"
    GrLivArea:int=Field(1600,ge=200,le=10000)
    FullBath:int=Field(2,ge=0,le=6)
    HalfBath:int=Field(1,ge=0,le=4)
    BsmtFullBath:int=Field(0,ge=0,le=4)
    BsmtHalfBath:int=Field(0,ge=0,le=4)
    TotalBsmtSF:int=Field(800,ge=0,le=6000)
    first_flr_sf:int=Field(900,alias="1stFlrSF",ge=100,le=5000)
    second_flr_sf:int=Field(700,alias="2ndFlrSF",ge=0,le=5000)
    GarageCars:int=Field(2,ge=0,le=5)
    GarageArea:int=Field(500,ge=0,le=2000)
    OpenPorchSF:int=Field(40,ge=0,le=1000)
    EnclosedPorch:int=Field(0,ge=0,le=1000)
    three_ssn_porch:int=Field(0,alias="3SsnPorch",ge=0,le=1000)
    ScreenPorch:int=Field(0,ge=0,le=1000)
    def model_payload(self):
        d=self.model_dump(by_alias=True)
        return d
