
from flask import Flask, render_template, request, jsonify
from rag import answer_question

app = Flask(__name__)


# Display chatbot webpage
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# Receive question and return AI-generated answer
@app.route("/ask", methods=["POST"])
def ask():

    try:
        # Get JSON data from frontend
        data = request.get_json(silent=True) or {}

        question = data.get("question", "")

        # Reject empty questions
        if not isinstance(question, str) or not question.strip():
            return jsonify({
                "error": "Please enter a question."
            }), 400

        # Get answer from RAG system
        result = answer_question(question.strip())

        # Return answer and sources
        return jsonify({
            "answer": result["answer"],
            "sources": result["sources"]
        }), 200

    except Exception:
        # Print detailed error in terminal/server logs
        app.logger.exception("Error processing question")

        # Don't expose internal errors to the user
        return jsonify({
            "error": "Something went wrong while processing your question. Please try again."
        }), 500


# Run Flask only when this file is executed directly
if __name__ == "__main__":
    app.run(debug=False)
