# Reproduce

Use Python 3.11 or 3.12 from the project root. Run once with network access. Raw files stay under data/raw. For an offline run supply train.csv and test.csv there. The final command refreshes the figures and the generated section of README.md.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py
~~~
