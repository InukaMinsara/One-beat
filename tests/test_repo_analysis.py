from masterai.code_analysis import analyze_python_file, analyze_repository


def test_python_analysis_counts_functions_and_classes(tmp_path):
    file_path = tmp_path / "sample.py"
    file_path.write_text(
        "import os\nclass Example:\n    def run(self):\n        return os.getcwd()\n",
        encoding="utf-8",
    )
    report = analyze_python_file(file_path)
    assert report["functions"] == 1
    assert report["classes"] == 1
    assert "os" in report["imports"]
    assert report["syntax_error"] is None


def test_repository_reports_python_syntax_error(tmp_path):
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    report = analyze_repository(tmp_path)
    assert report["python_file_count"] == 1
    assert len(report["python_syntax_errors"]) == 1
