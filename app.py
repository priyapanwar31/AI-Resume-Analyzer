from flask import Flask, render_template, request
import PyPDF2
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def extract_text_from_pdf(pdf_path):
    text = ""

    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:
            extracted = page.extract_text()

            if extracted:
                text += extracted

    return text


def get_match_score(resume_text, job_description):

    content = [resume_text, job_description]

    cv = CountVectorizer()

    matrix = cv.fit_transform(content)

    similarity = cosine_similarity(matrix)[0][1]

    return round(similarity * 100, 2)


@app.route('/', methods=['GET', 'POST'])
def index():

    score = None

    if request.method == 'POST':

        pdf = request.files['resume']

        job_description = request.form['job_description']

        pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], pdf.filename)

        pdf.save(pdf_path)

        resume_text = extract_text_from_pdf(pdf_path)
        print(resume_text)

        score = get_match_score(resume_text, job_description)

    return render_template('index.html', score=score)


if __name__ == '__main__':
    app.run(debug=True)