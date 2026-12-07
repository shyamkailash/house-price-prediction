// Exact categorical options extracted from models/best_house_price_model.joblib

export const NEIGHBORHOOD_OPTIONS = [
  "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor",
  "Edwards", "Gilbert", "Greens", "GrnHill", "IDOTRR", "Landmrk", "MeadowV",
  "Mitchel", "NAmes", "NPkVill", "NWAmes", "NoRidge", "NridgHt", "OldTown",
  "SWISU", "Sawyer", "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
];

export const MS_ZONING_OPTIONS = ["A (agr)", "C (all)", "FV", "I (all)", "RH", "RL", "RM"];
export const HOUSE_STYLE_OPTIONS = ["1.5Fin", "1.5Unf", "1Story", "2.5Fin", "2.5Unf", "2Story", "SFoyer", "SLvl"];
export const BLDG_TYPE_OPTIONS = ["1Fam", "2fmCon", "Duplex", "Twnhs", "TwnhsE"];
export const QUALITY_GRADE_OPTIONS = [
  { value: "Ex", label: "Ex (Excellent)" },
  { value: "Gd", label: "Gd (Good)" },
  { value: "TA", label: "TA (Typical/Average)" },
  { value: "Fa", label: "Fa (Fair)" },
];
export const GARAGE_TYPE_OPTIONS = [
  "Attchd", "Detchd", "BuiltIn", "Basment", "CarPort", "2Types", "None",
];
export const SALE_CONDITION_OPTIONS = [
  "Normal", "Partial", "Abnorml", "Family", "Alloca", "AdjLand",
];

export const DEFAULT_FORM_VALUES = {
  Neighborhood: "CollgCr",
  "Gr Liv Area": 1710,
  "Total Bsmt SF": 856,
  "Full Bath": 2,
  "Half Bath": 1,
  "Bsmt Full Bath": 1,
  "Bsmt Half Bath": 0,
  "Overall Qual": 7,
  "Overall Cond": 5,
  "Year Built": 2003,
  "Year Remod/Add": 2003,
  "Yr Sold": 2008,
  "Garage Area": 548,
  "Garage Cars": 2,
  "Lot Area": 8450,
  "Open Porch SF": 61,
  "Enclosed Porch": 0,
  "3Ssn Porch": 0,
  "Screen Porch": 0,
  // Optional extra_features
  "MS Zoning": "RL",
  "House Style": "2Story",
  "Bldg Type": "1Fam",
  "Kitchen Qual": "Gd",
  "Exter Qual": "Gd",
  "Garage Type": "Attchd",
  "Sale Condition": "Normal",
  "Bedroom AbvGr": 3,
  "Central Air": true,
};
