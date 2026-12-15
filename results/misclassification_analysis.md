# Misclassification Analysis

Total test samples: 219 | Misclassified: 12

## Failure Categories

| Failure Category | Count |
| --- | ---: |
| No logo candidate detected (empty/SVG/CSS background) | 11 |
| Keyword-domain overlap (generic/brand keyword present in URL) | 2 |
| Borderline visual + textual feature combination | 1 |

## Sample-by-Sample Inspection

| Site ID | Actual | Predicted | Domain | Has Logo | Keywords | OCR Text | Failure Category |
| --- | --- | --- | --- | :---: | --- | --- | --- |
| legit_site_0328 | Legitimate | Phishing | cloudflareinsights.com | 0 | cloudflare, web, analytics |  | No logo candidate detected (empty/SVG/CSS background) |
| phish_site_0127 | Phishing | Legitimate | kaistudio.ru | 0 | kaiassist, shizuku, originos |  | No logo candidate detected (empty/SVG/CSS background) |
| legit_site_0816 | Legitimate | Phishing | claudeusercontent.com | 0 | claude, anthropic, code |  | No logo candidate detected (empty/SVG/CSS background) |
| phish_site_4457 | Phishing | Legitimate | argocts.com | 0 | services, business, cybersecurity |  | No logo candidate detected (empty/SVG/CSS background); Keyword-domain overlap (generic/brand keyword present in URL) |
| legit_site_0890 | Legitimate | Phishing | mercadolibre.com.mx | 0 | mercado, libre, para |  | No logo candidate detected (empty/SVG/CSS background) |
| phish_site_3971 | Phishing | Legitimate | netflixzap.com | 0 | netflixzap, atendimento, whatsapp |  | No logo candidate detected (empty/SVG/CSS background); Keyword-domain overlap (generic/brand keyword present in URL) |
| legit_site_0047 | Legitimate | Phishing | bing.com | 0 | microsoft, bing, videos |  | No logo candidate detected (empty/SVG/CSS background) |
| legit_site_0533 | Legitimate | Phishing | openlibrary.org | 1 | library, book, books | » Internet Archive logo | Borderline visual + textual feature combination |
| legit_site_0166 | Legitimate | Phishing | creativecommons.org | 0 | commons, creative, public |  | No logo candidate detected (empty/SVG/CSS background) |
| legit_site_0643 | Legitimate | Phishing | alexa.com | 0 | alexa, devices, echo |  | No logo candidate detected (empty/SVG/CSS background) |
| phish_site_4250 | Phishing | Legitimate | fedexsv.com | 0 | domain, default, server |  | No logo candidate detected (empty/SVG/CSS background) |
| legit_site_0490 | Legitimate | Phishing | tplinkcloud.com | 0 | cloud, app, camera |  | No logo candidate detected (empty/SVG/CSS background) |
