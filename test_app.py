import unittest

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_controls(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        default = app.metric[0].value
        app.slider[0].set_value(150)
        app.slider[1].set_value(40)
        app.radio[0].set_value("baseline")
        app.run()
        self.assertFalse(app.exception)
        self.assertNotEqual(default, app.metric[0].value)
