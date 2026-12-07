import { useState } from "react";
import { Calculator, RotateCcw } from "lucide-react";
import {
  BLDG_TYPE_OPTIONS,
  DEFAULT_FORM_VALUES,
  GARAGE_TYPE_OPTIONS,
  HOUSE_STYLE_OPTIONS,
  MS_ZONING_OPTIONS,
  NEIGHBORHOOD_OPTIONS,
  QUALITY_GRADE_OPTIONS,
  SALE_CONDITION_OPTIONS,
} from "../constants/propertyOptions";

export default function PropertyForm({ onSubmit, isLoading }) {
  const [formValues, setFormValues] = useState(DEFAULT_FORM_VALUES);
  const [validationErrors, setValidationErrors] = useState({});

  function handleChange(field, value) {
    setFormValues((prev) => ({ ...prev, [field]: value }));
    if (validationErrors[field]) {
      setValidationErrors((prev) => {
        const updated = { ...prev };
        delete updated[field];
        return updated;
      });
    }
  }

  function validateInputs(values) {
    const errors = {};
    const requiredNumericFields = [
      "Gr Liv Area",
      "Total Bsmt SF",
      "Lot Area",
      "Overall Qual",
      "Overall Cond",
      "Year Built",
      "Year Remod/Add",
      "Yr Sold",
      "Garage Cars",
      "Garage Area",
      "Full Bath",
      "Half Bath",
      "Bsmt Full Bath",
      "Bsmt Half Bath",
      "Open Porch SF",
      "Enclosed Porch",
      "3Ssn Porch",
      "Screen Porch",
    ];

    for (const field of requiredNumericFields) {
      const raw = values[field];
      if (raw === "" || raw === null || raw === undefined || Number.isNaN(Number(raw))) {
        errors[field] = "This required field cannot be empty.";
      }
    }

    if (!values.Neighborhood) errors.Neighborhood = "Neighborhood is required.";
    if (!errors["Gr Liv Area"] && !(Number(values["Gr Liv Area"]) > 0 && Number(values["Gr Liv Area"]) <= 20000)) {
      errors["Gr Liv Area"] = "Must be between 1 and 20,000 sq. ft.";
    }
    if (!errors["Total Bsmt SF"] && !(Number(values["Total Bsmt SF"]) >= 0 && Number(values["Total Bsmt SF"]) <= 20000)) {
      errors["Total Bsmt SF"] = "Must be between 0 and 20,000 sq. ft.";
    }
    if (!errors["Lot Area"] && !(Number(values["Lot Area"]) > 0 && Number(values["Lot Area"]) <= 500000)) {
      errors["Lot Area"] = "Must be between 1 and 500,000 sq. ft.";
    }
    if (!errors["Overall Qual"] && !(Number(values["Overall Qual"]) >= 1 && Number(values["Overall Qual"]) <= 10)) {
      errors["Overall Qual"] = "Quality rating must be 1 to 10.";
    }
    if (!errors["Overall Cond"] && !(Number(values["Overall Cond"]) >= 1 && Number(values["Overall Cond"]) <= 10)) {
      errors["Overall Cond"] = "Condition rating must be 1 to 10.";
    }
    if (!errors["Year Built"] && !(Number(values["Year Built"]) >= 1850 && Number(values["Year Built"]) <= 2010)) {
      errors["Year Built"] = "Year Built must be between 1850 and 2010.";
    }
    if (!errors["Year Remod/Add"] && !(Number(values["Year Remod/Add"]) >= 1850 && Number(values["Year Remod/Add"]) <= 2010)) {
      errors["Year Remod/Add"] = "Remodel Year must be between 1850 and 2010.";
    }
    if (!errors["Yr Sold"] && !(Number(values["Yr Sold"]) >= 2006 && Number(values["Yr Sold"]) <= 2010)) {
      errors["Yr Sold"] = "Sale Year must be within supported dataset range (2006–2010).";
    }
    if (!errors["Year Built"] && !errors["Year Remod/Add"] && Number(values["Year Built"]) > Number(values["Year Remod/Add"])) {
      errors["Year Remod/Add"] = "Remodel Year cannot be earlier than Year Built.";
    }
    if (!errors["Year Remod/Add"] && !errors["Yr Sold"] && Number(values["Year Remod/Add"]) > Number(values["Yr Sold"])) {
      errors["Year Remod/Add"] = "Remodel Year cannot be later than Year Sold.";
    }
    if (!errors["Year Built"] && !errors["Yr Sold"] && Number(values["Year Built"]) > Number(values["Yr Sold"])) {
      errors["Year Built"] = "Year Built cannot be later than Year Sold.";
    }
    if (!errors["Garage Area"] && (Number(values["Garage Area"]) < 0 || Number(values["Garage Area"]) > 5000)) {
      errors["Garage Area"] = "Must be between 0 and 5,000 sq. ft.";
    }
    if (!errors["Garage Cars"] && (Number(values["Garage Cars"]) < 0 || Number(values["Garage Cars"]) > 10)) {
      errors["Garage Cars"] = "Must be between 0 and 10.";
    }
    if (!errors["Garage Area"] && !errors["Garage Cars"]) {
      const gArea = Number(values["Garage Area"]);
      const gCars = Number(values["Garage Cars"]);
      if ((gArea === 0 && gCars > 0) || (gArea > 0 && gCars === 0)) {
        errors["Garage Area"] = "Garage Area and Garage Cars must both be 0 or both be > 0.";
        errors["Garage Cars"] = "Garage Area and Garage Cars must both be 0 or both be > 0.";
      }
      if (values["Garage Type"] === "None" && (gArea > 0 || gCars > 0)) {
        errors["Garage Type"] = "Garage Type cannot be 'None' when Garage Area or Cars > 0.";
      }
    }
    if (values["Bedroom AbvGr"] !== "" && Number(values["Bedroom AbvGr"]) < 0) {
      errors["Bedroom AbvGr"] = "Bedrooms cannot be negative.";
    }
    const countFields = ["Full Bath", "Half Bath", "Bsmt Full Bath", "Bsmt Half Bath"];
    for (const f of countFields) {
      if (!errors[f] && (Number(values[f]) < 0 || Number(values[f]) > 10)) {
        errors[f] = "Must be between 0 and 10.";
      }
    }
    const porchFields = ["Open Porch SF", "Enclosed Porch", "3Ssn Porch", "Screen Porch"];
    for (const f of porchFields) {
      if (!errors[f] && (Number(values[f]) < 0 || Number(values[f]) > 5000)) {
        errors[f] = "Must be between 0 and 5,000 sq. ft.";
      }
    }
    return errors;
  }

  function handleFormSubmit(event) {
    event.preventDefault();
    const errors = validateInputs(formValues);
    if (Object.keys(errors).length > 0) {
      setValidationErrors(errors);
      return;
    }

    const payload = {
      Neighborhood: formValues.Neighborhood,
      "Gr Liv Area": Number(formValues["Gr Liv Area"]),
      "Total Bsmt SF": Number(formValues["Total Bsmt SF"]),
      "Full Bath": Number(formValues["Full Bath"]),
      "Half Bath": Number(formValues["Half Bath"]),
      "Bsmt Full Bath": Number(formValues["Bsmt Full Bath"]),
      "Bsmt Half Bath": Number(formValues["Bsmt Half Bath"]),
      "Overall Qual": Number(formValues["Overall Qual"]),
      "Overall Cond": Number(formValues["Overall Cond"]),
      "Year Built": Number(formValues["Year Built"]),
      "Year Remod/Add": Number(formValues["Year Remod/Add"]),
      "Yr Sold": Number(formValues["Yr Sold"]),
      "Garage Area": Number(formValues["Garage Area"]),
      "Garage Cars": Number(formValues["Garage Cars"]),
      "Lot Area": Number(formValues["Lot Area"]),
      "Open Porch SF": Number(formValues["Open Porch SF"]),
      "Enclosed Porch": Number(formValues["Enclosed Porch"]),
      "3Ssn Porch": Number(formValues["3Ssn Porch"]),
      "Screen Porch": Number(formValues["Screen Porch"]),
      extra_features: {
        "MS Zoning": formValues["MS Zoning"],
        "House Style": formValues["House Style"],
        "Bldg Type": formValues["Bldg Type"],
        "Kitchen Qual": formValues["Kitchen Qual"],
        "Exter Qual": formValues["Exter Qual"],
        "Garage Type": formValues["Garage Type"],
        "Sale Condition": formValues["Sale Condition"],
        "Bedroom AbvGr": Number(formValues["Bedroom AbvGr"]),
        "Central Air": formValues["Central Air"] ? "Y" : "N",
      },
    };

    onSubmit(payload);
  }

  function handleReset() {
    setFormValues(DEFAULT_FORM_VALUES);
    setValidationErrors({});
  }

  return (
    <form className="card property-form" onSubmit={handleFormSubmit} noValidate>
      <div className="form-header">
        <div>
          <h2>Property Characteristics</h2>
          <p className="muted-text">
            Fields marked with <span className="required-star">*</span> are required.
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={handleReset} disabled={isLoading}>
          <RotateCcw size={15} />
          <span>Reset</span>
        </button>
      </div>

      {/* Section 1: Location & Lot */}
      <fieldset className="form-section">
        <legend>Location &amp; Lot</legend>
        <div className="form-grid">
          <div className="form-field">
            <label htmlFor="Neighborhood">
              Neighborhood <span className="required-star">*</span>
            </label>
            <select
              id="Neighborhood"
              value={formValues.Neighborhood}
              onChange={(e) => handleChange("Neighborhood", e.target.value)}
            >
              {NEIGHBORHOOD_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
            {validationErrors.Neighborhood && <span className="field-error">{validationErrors.Neighborhood}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Lot Area">
              Lot Area (sq. ft.) <span className="required-star">*</span>
            </label>
            <input
              id="Lot Area"
              type="number"
              min="1"
              max="500000"
              value={formValues["Lot Area"]}
              onChange={(e) => handleChange("Lot Area", e.target.value)}
            />
            {validationErrors["Lot Area"] && <span className="field-error">{validationErrors["Lot Area"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="MS Zoning">Zoning Classification</label>
            <select
              id="MS Zoning"
              value={formValues["MS Zoning"]}
              onChange={(e) => handleChange("MS Zoning", e.target.value)}
            >
              {MS_ZONING_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>

          <div className="form-field">
            <label htmlFor="Bldg Type">Building Type</label>
            <select
              id="Bldg Type"
              value={formValues["Bldg Type"]}
              onChange={(e) => handleChange("Bldg Type", e.target.value)}
            >
              {BLDG_TYPE_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>
        </div>
      </fieldset>

      {/* Section 2: Size & Bathrooms */}
      <fieldset className="form-section">
        <legend>Living Area &amp; Bathrooms</legend>
        <div className="form-grid">
          <div className="form-field">
            <label htmlFor="Gr Liv Area">
              Above-Grade Living Area (sq. ft.) <span className="required-star">*</span>
            </label>
            <input
              id="Gr Liv Area"
              type="number"
              min="1"
              max="20000"
              value={formValues["Gr Liv Area"]}
              onChange={(e) => handleChange("Gr Liv Area", e.target.value)}
            />
            {validationErrors["Gr Liv Area"] && <span className="field-error">{validationErrors["Gr Liv Area"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Total Bsmt SF">
              Total Basement Area (sq. ft.) <span className="required-star">*</span>
            </label>
            <input
              id="Total Bsmt SF"
              type="number"
              min="0"
              max="20000"
              value={formValues["Total Bsmt SF"]}
              onChange={(e) => handleChange("Total Bsmt SF", e.target.value)}
            />
            {validationErrors["Total Bsmt SF"] && <span className="field-error">{validationErrors["Total Bsmt SF"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Bedroom AbvGr">Bedrooms Above Grade</label>
            <input
              id="Bedroom AbvGr"
              type="number"
              min="0"
              max="15"
              value={formValues["Bedroom AbvGr"]}
              onChange={(e) => handleChange("Bedroom AbvGr", e.target.value)}
            />
            {validationErrors["Bedroom AbvGr"] && <span className="field-error">{validationErrors["Bedroom AbvGr"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="House Style">House Style</label>
            <select
              id="House Style"
              value={formValues["House Style"]}
              onChange={(e) => handleChange("House Style", e.target.value)}
            >
              {HOUSE_STYLE_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>

          <div className="form-field">
            <label htmlFor="Full Bath">
              Full Baths <span className="required-star">*</span>
            </label>
            <input
              id="Full Bath"
              type="number"
              min="0"
              max="10"
              value={formValues["Full Bath"]}
              onChange={(e) => handleChange("Full Bath", e.target.value)}
            />
            {validationErrors["Full Bath"] && <span className="field-error">{validationErrors["Full Bath"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Half Bath">
              Half Baths <span className="required-star">*</span>
            </label>
            <input
              id="Half Bath"
              type="number"
              min="0"
              max="10"
              value={formValues["Half Bath"]}
              onChange={(e) => handleChange("Half Bath", e.target.value)}
            />
            {validationErrors["Half Bath"] && <span className="field-error">{validationErrors["Half Bath"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Bsmt Full Bath">
              Basement Full Baths <span className="required-star">*</span>
            </label>
            <input
              id="Bsmt Full Bath"
              type="number"
              min="0"
              max="10"
              value={formValues["Bsmt Full Bath"]}
              onChange={(e) => handleChange("Bsmt Full Bath", e.target.value)}
            />
            {validationErrors["Bsmt Full Bath"] && <span className="field-error">{validationErrors["Bsmt Full Bath"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Bsmt Half Bath">
              Basement Half Baths <span className="required-star">*</span>
            </label>
            <input
              id="Bsmt Half Bath"
              type="number"
              min="0"
              max="10"
              value={formValues["Bsmt Half Bath"]}
              onChange={(e) => handleChange("Bsmt Half Bath", e.target.value)}
            />
            {validationErrors["Bsmt Half Bath"] && <span className="field-error">{validationErrors["Bsmt Half Bath"]}</span>}
          </div>
        </div>
      </fieldset>

      {/* Section 3: Quality & Construction Years */}
      <fieldset className="form-section">
        <legend>Quality, Condition &amp; Age</legend>
        <div className="form-grid">
          <div className="form-field">
            <label htmlFor="Overall Qual">
              Overall Quality (1–10) <span className="required-star">*</span>
            </label>
            <input
              id="Overall Qual"
              type="number"
              min="1"
              max="10"
              value={formValues["Overall Qual"]}
              onChange={(e) => handleChange("Overall Qual", e.target.value)}
            />
            {validationErrors["Overall Qual"] && <span className="field-error">{validationErrors["Overall Qual"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Overall Cond">
              Overall Condition (1–10) <span className="required-star">*</span>
            </label>
            <input
              id="Overall Cond"
              type="number"
              min="1"
              max="10"
              value={formValues["Overall Cond"]}
              onChange={(e) => handleChange("Overall Cond", e.target.value)}
            />
            {validationErrors["Overall Cond"] && <span className="field-error">{validationErrors["Overall Cond"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Year Built">
              Year Built <span className="required-star">*</span>
            </label>
            <input
              id="Year Built"
              type="number"
              min="1850"
              max="2030"
              value={formValues["Year Built"]}
              onChange={(e) => handleChange("Year Built", e.target.value)}
            />
            {validationErrors["Year Built"] && <span className="field-error">{validationErrors["Year Built"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Year Remod/Add">
              Remodel Year <span className="required-star">*</span>
            </label>
            <input
              id="Year Remod/Add"
              type="number"
              min="1850"
              max="2030"
              value={formValues["Year Remod/Add"]}
              onChange={(e) => handleChange("Year Remod/Add", e.target.value)}
            />
            {validationErrors["Year Remod/Add"] && <span className="field-error">{validationErrors["Year Remod/Add"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Yr Sold">
              Year Sold (2006–2010) <span className="required-star">*</span>
            </label>
            <input
              id="Yr Sold"
              type="number"
              min="2006"
              max="2010"
              value={formValues["Yr Sold"]}
              onChange={(e) => handleChange("Yr Sold", e.target.value)}
            />
            {validationErrors["Yr Sold"] && <span className="field-error">{validationErrors["Yr Sold"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Kitchen Qual">Kitchen Quality</label>
            <select
              id="Kitchen Qual"
              value={formValues["Kitchen Qual"]}
              onChange={(e) => handleChange("Kitchen Qual", e.target.value)}
            >
              {QUALITY_GRADE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>{opt.label}</option>
              ))}
            </select>
          </div>

          <div className="form-field">
            <label htmlFor="Exter Qual">Exterior Quality</label>
            <select
              id="Exter Qual"
              value={formValues["Exter Qual"]}
              onChange={(e) => handleChange("Exter Qual", e.target.value)}
            >
              {QUALITY_GRADE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>{opt.label}</option>
              ))}
            </select>
          </div>

          <div className="form-field">
            <label htmlFor="Sale Condition">Sale Condition</label>
            <select
              id="Sale Condition"
              value={formValues["Sale Condition"]}
              onChange={(e) => handleChange("Sale Condition", e.target.value)}
            >
              {SALE_CONDITION_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>
        </div>

        <label className="checkbox-field" htmlFor="Central Air">
          <input
            id="Central Air"
            type="checkbox"
            checked={Boolean(formValues["Central Air"])}
            onChange={(e) => handleChange("Central Air", e.target.checked)}
          />
          <span>Central Air Conditioning installed</span>
        </label>
      </fieldset>

      {/* Section 4: Garage & Porches */}
      <fieldset className="form-section">
        <legend>Garage &amp; Porch Details</legend>
        <div className="form-grid">
          <div className="form-field">
            <label htmlFor="Garage Type">Garage Type</label>
            <select
              id="Garage Type"
              value={formValues["Garage Type"]}
              onChange={(e) => handleChange("Garage Type", e.target.value)}
            >
              {GARAGE_TYPE_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
            {validationErrors["Garage Type"] && <span className="field-error">{validationErrors["Garage Type"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Garage Cars">
              Garage Cars <span className="required-star">*</span>
            </label>
            <input
              id="Garage Cars"
              type="number"
              min="0"
              max="10"
              value={formValues["Garage Cars"]}
              onChange={(e) => handleChange("Garage Cars", e.target.value)}
            />
            {validationErrors["Garage Cars"] && <span className="field-error">{validationErrors["Garage Cars"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Garage Area">
              Garage Area (sq. ft.) <span className="required-star">*</span>
            </label>
            <input
              id="Garage Area"
              type="number"
              min="0"
              max="5000"
              value={formValues["Garage Area"]}
              onChange={(e) => handleChange("Garage Area", e.target.value)}
            />
            {validationErrors["Garage Area"] && <span className="field-error">{validationErrors["Garage Area"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Open Porch SF">
              Open Porch (sq. ft.) <span className="required-star">*</span>
            </label>
            <input
              id="Open Porch SF"
              type="number"
              min="0"
              max="5000"
              value={formValues["Open Porch SF"]}
              onChange={(e) => handleChange("Open Porch SF", e.target.value)}
            />
            {validationErrors["Open Porch SF"] && <span className="field-error">{validationErrors["Open Porch SF"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Enclosed Porch">
              Enclosed Porch (sq. ft.) <span className="required-star">*</span>
            </label>
            <input
              id="Enclosed Porch"
              type="number"
              min="0"
              max="5000"
              value={formValues["Enclosed Porch"]}
              onChange={(e) => handleChange("Enclosed Porch", e.target.value)}
            />
            {validationErrors["Enclosed Porch"] && <span className="field-error">{validationErrors["Enclosed Porch"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="3Ssn Porch">
              3-Season Porch (sq. ft.) <span className="required-star">*</span>
            </label>
            <input
              id="3Ssn Porch"
              type="number"
              min="0"
              max="5000"
              value={formValues["3Ssn Porch"]}
              onChange={(e) => handleChange("3Ssn Porch", e.target.value)}
            />
            {validationErrors["3Ssn Porch"] && <span className="field-error">{validationErrors["3Ssn Porch"]}</span>}
          </div>

          <div className="form-field">
            <label htmlFor="Screen Porch">
              Screen Porch (sq. ft.) <span className="required-star">*</span>
            </label>
            <input
              id="Screen Porch"
              type="number"
              min="0"
              max="5000"
              value={formValues["Screen Porch"]}
              onChange={(e) => handleChange("Screen Porch", e.target.value)}
            />
            {validationErrors["Screen Porch"] && <span className="field-error">{validationErrors["Screen Porch"]}</span>}
          </div>
        </div>
      </fieldset>

      <button type="submit" className="btn-primary submit-btn" disabled={isLoading}>
        <Calculator size={18} />
        <span>{isLoading ? "Estimating Price..." : "Estimate House Price"}</span>
      </button>
    </form>
  );
}
