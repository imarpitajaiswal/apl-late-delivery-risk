from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=30).run()
assert not app.exception, app.exception
app.slider[0].set_value(0.8).run()
assert not app.exception
print("Passed", [x.value for x in app.metric])
