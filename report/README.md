# 보고서 편집

이 자료는 24쪽 보고서와 함께 만든 이전 버전을 기준으로 합니다. 실제 제출 파일은 [최종 제출 ZIP](../final/README.md)에 있습니다.


[원본 PDF](../submission/202655251_report.pdf)에는 본문 22쪽과 참고 문헌 2쪽이 있습니다. [한국어 원고](manuscript.ko.md)는 다른 AI에게 전달하거나 문장별로 검토하기 위한 텍스트입니다.

## 편집 기준

- [index.html](index.html)을 브라우저에서 열면 오프라인에서도 그림과 글꼴을 불러옵니다. 한 페이지는 `section` 한 개입니다. 최종 인쇄 문구는 이 파일에서 수정합니다.
- [print.css](print.css)는 A4 여백, 글꼴과 색상, 표 모양을 정합니다. [글꼴 사용 조건](fonts/OFL.txt)은 Noto Sans KR 파일에 적용됩니다.
- [images](images)는 PDF에 들어 있던 JPEG 그림 48개입니다. 한 그림을 두 곳에서 사용해 페이지에 표시되는 총수는 49개입니다.
- 표 19개는 HTML 표입니다. 그래프와 도식 12개는 HTML 안에 들어 있는 SVG입니다. [charts](charts)는 이를 별도로 연 파일입니다. 벡터 편집기에서 바꾼 그림은 같은 쪽 HTML의 `<svg>` 부분에도 반영하세요. 수치 변경 시 글자와 도형의 좌표를 함께 확인합니다.

## 편집한 HTML을 원고로 내보내기

저장소 최상위 폴더에서 실행합니다. Markdown에서 먼저 작업했다면 수정 내용을 HTML로 옮긴 후 실행하세요. 기존 Markdown과 개별 SVG를 다시 씁니다.

```sh
python -m pip install lxml
python tools/export_report.py
```

## PDF 만들기

Node.js와 Playwright를 사용합니다. 브라우저의 인쇄 메뉴를 이용할 때는 A4, 배율 100%, 여백 없음, 배경 그래픽 표시, 머리글과 바닥글 해제로 설정합니다.

```sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node tools/print_report.cjs
```

도구가 그림과 글꼴, 내부 참조와 본문 넘침을 확인한 뒤 `build/edited.pdf`를 생성합니다. 시스템 Chrome을 사용하려면 환경 변수 `CHROME_CHANNEL`을 `chrome`으로 설정합니다. PDF 출력 엔진에 따라 압축 방식과 개행이 달라질 수 있습니다. 최종 비교 기준은 제출 PDF입니다.
