up:
	docker compose up --build

run:
	docker compose exec ml node index.js

debug:
	docker compose exec ml node --inspect-brk=0.0.0.0:9229 index.js
