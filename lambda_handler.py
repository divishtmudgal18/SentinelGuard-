from mangum import Mangum

from sentinel.api import create_app

handler = Mangum(create_app(serverless=True), lifespan="on")
