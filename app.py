
from flask import Flask, render_template, request, send_file
import joblib
import numpy as np

import os
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# Load trained model AND the means
model_path = os.path.join('model', 'disease_model.pkl')
means_path = os.path.join('model', 'feature_means.pkl')

model = None
feature_means = None

try:
    model = joblib.load(model_path)
    feature_means = joblib.load(means_path) # Load the averages we saved
    print(" Model and Means loaded successfully!")
except Exception as e:
    print(f" Error loading model/means: {e}")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None or feature_means is None:
            return render_template('error.html', error="Model not loaded properly")

        # 1. Get User Input (3 Features)
        age = float(request.form['age'])
        glucose = float(request.form['glucose'])
        blood_pressure = float(request.form['blood_pressure'])

        # Validate inputs
        if not (0 <= age <= 150):
            return render_template('error.html', error="Age must be between 0 and 150")
        if not (0 <= glucose <= 500):
            return render_template('error.html', error="Glucose must be between 0 and 500")
        if not (0 <= blood_pressure <= 300):
            return render_template('error.html', error="Blood Pressure must be between 0 and 300")

        # 2. IMPUTATION LOGIC (The "Magic" Step from your Report)
        # We need to create a row with ALL 8 features.
        # We use User Input for 3, and Dataset Means for the other 5.
        
        # Mapping input to the correct feature order of Pima dataset:
        # [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age]
        
        input_data = pd.DataFrame([{
            'Pregnancies': feature_means['Pregnancies'],     # Imputed
            'Glucose': glucose,                              # User Input
            'BloodPressure': blood_pressure,                 # User Input
            'SkinThickness': feature_means['SkinThickness'], # Imputed
            'Insulin': feature_means['Insulin'],             # Imputed
            'BMI': feature_means['BMI'],                     # Imputed
            'DiabetesPedigreeFunction': feature_means['DiabetesPedigreeFunction'], # Imputed
            'Age': age                                       # User Input
        }])
        
        # 3. Predict
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        # Convert to readable output
        result_text = "High Risk" if prediction == 1 else "Low Risk"
        risk_probability = probability[1] if prediction == 1 else probability[0]

        # Generate PDF report
        pdf_file = generate_pdf(age, glucose, blood_pressure, result_text, f"{risk_probability:.2%}")

        return render_template('result.html',
                               result=result_text,
                               report_file=pdf_file,
                               probability=f"{risk_probability:.2%}")

    except Exception as e:
        return render_template('error.html', error=f"Prediction error: {str(e)}")


from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.units import inch
from PIL import Image as PILImage, ImageOps, ImageDraw

def mask_oval_image(image_path, output_path):
    # Process image to make it oval/circular
    try:
        with PILImage.open(image_path) as img:
            img = img.convert("RGBA")
            size = (img.size[0], img.size[1])
            mask = PILImage.new('L', size, 0)
            draw = ImageDraw.Draw(mask)
            draw.ellipse((0, 0) + size, fill=255)
            output = ImageOps.fit(img, mask.size, centering=(0.5, 0.5))
            output.putalpha(mask)
            output.save(output_path, quality=95)
            return True
    except Exception as e:
        print(f"Image processing error: {e}")
        return False

def generate_pdf(age, glucose, blood_pressure, prediction, probability):
    # Ensure reports folder exists
    if not os.path.exists("reports"):
        os.makedirs("reports")

    file_name = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    full_path = os.path.join("reports", file_name)

    doc = SimpleDocTemplate(full_path, pagesize=A4,
                            rightMargin=50, leftMargin=50,
                            topMargin=50, bottomMargin=50)

    Story = []
    
    # --- Styles ---
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Center', alignment=1))
    
    # --- Logo (Oval) ---
    logo_path = os.path.join('static', 'images', 'logo.jpg')
    temp_logo_path = os.path.join('static', 'images', 'logo_temp_oval.png')
    
    logo_to_use = None
    if os.path.exists(logo_path):
        if mask_oval_image(logo_path, temp_logo_path):
            logo_to_use = temp_logo_path
        else:
            logo_to_use = logo_path # Fallback
            
    if logo_to_use:
        im = Image(logo_to_use, width=1.4*inch, height=1.4*inch)
        im.hAlign = 'CENTER'
        Story.append(im)
        Story.append(Spacer(1, 10))

    # --- Header ---
    title = Paragraph('<font size=22 color="#2c3e50"><b>Disease Prediction Report</b></font>', styles['Center'])
    Story.append(title)
    Story.append(Spacer(1, 15))  # Fixed: Added spacer to prevent overlap
    
    date_str = datetime.now().strftime('%B %d, %Y • %I:%M %p')
    date_text = Paragraph(f'<font size=10 color="#7f8c8d">{date_str}</font>', styles['Center'])
    Story.append(date_text)
    Story.append(Spacer(1, 25))

    # --- Patient Data Table ---
    data = [
        ['Parameter', 'Value', 'Unit'],
        ['Age', f"{age}", 'years'],
        ['Glucose Level', f"{glucose}", 'mg/dL'],
        ['Blood Pressure', f"{blood_pressure}", 'mmHg'],
    ]

    t = Table(data, colWidths=[2.5*inch, 1.8*inch, 1.8*inch])
    t.hAlign = 'CENTER'
    t.setStyle(TableStyle([
        # Header Styling
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#2980b9")), # Changed to distinct Blue
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (0, -1), 'LEFT'),      # Parameter: Left Align
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),    # Value: Center Align
        ('ALIGN', (2, 0), (2, -1), 'LEFT'),      # Unit: Left Align
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('TOPPADDING', (0, 0), (-1, 0), 10),
        
        # Rows Styling
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor("#f8f9fa")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 11),
        ('ROWBACKGROUNDS', (1, 0), (-1, -1), [colors.white, colors.HexColor("#f0f3f4")]),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 12), # Added padding for text
    ]))
    Story.append(t)
    Story.append(Spacer(1, 35))

    # --- Result Section ---
    Story.append(Paragraph("Analysis Results", styles['Heading2']))
    Story.append(Spacer(1, 8))
    
    # Clean result box
    res_color = "#d63031" if prediction == "High Risk" else "#00b894" # Vibrant Red / Mint Green
    
    result_html = f"""
    <para align="left" spaceb="10">
        <font size=16 color="{res_color}"><b>{prediction}</b></font><br/>
        <font size=12 color="#636e72">Confidence Score: <b>{probability}</b></font>
    </para>
    """
    Story.append(Paragraph(result_html, styles['Normal']))
    Story.append(Spacer(1, 20))

    # --- Recommendation ---
    Story.append(Paragraph("Recommendation", styles['Heading3']))
    Story.append(Spacer(1, 5))
    
    if prediction == "High Risk":
        rec_text = "Based on the analysis, there is a substantial indication of potential health risk. " \
                   "We strongly advise consulting a specialist for further testing. " \
                   "Monitor blood glucose and blood pressure regularly."
    else:
        rec_text = "The analysis indicates a lower risk profile. " \
                   "Maintain a balanced diet, exercise regularly, and keep up with routine health checkups."
    
    Story.append(Paragraph(rec_text, styles['Normal']))
    Story.append(Spacer(1, 40))
    
    # --- Footer ---
    footer_text = '<font size=8 color="#b2bec3">Generated by Disease Prediction AI • Not for medical diagnosis</font>'
    Story.append(Paragraph(footer_text, styles['Center']))

    try:
        doc.build(Story)
        # Clean up temp file
        if logo_to_use == temp_logo_path and os.path.exists(temp_logo_path):
             os.remove(temp_logo_path)
    except Exception as e:
        print(f"PDF Build error: {e}")

    return file_name


@app.route('/download/<filename>')
def download_file(filename):
    try:
        return send_file(
            os.path.join('reports', filename),
            as_attachment=True,
            download_name=f"disease_prediction_report.pdf"
        )
    except Exception as e:
        return render_template('error.html', error=f"Download error: {str(e)}")


# Error handler
@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', error="Page not found"), 404


@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', error="Internal server error"), 500


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)