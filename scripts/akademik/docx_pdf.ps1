# Word ile içindekiler ve alanları günceller, belgeyi kaydeder ve PDF'e çevirir.
# Kullanım: powershell -File docx_pdf.ps1 -Docx "C:\yol\rapor.docx"
param([Parameter(Mandatory = $true)][string]$Docx)
$Docx = (Resolve-Path $Docx).Path
$Pdf = [System.IO.Path]::ChangeExtension($Docx, ".pdf")
$w = New-Object -ComObject Word.Application
$w.Visible = $false
try {
    $doc = $w.Documents.Open($Docx)
    $doc.TablesOfContents | ForEach-Object { $_.Update() }
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    $doc.SaveAs([ref]$Pdf, [ref]17)
    $n = $doc.ComputeStatistics(2)
    $doc.Close()
    Write-Output "PDF: $Pdf ($n sayfa)"
}
finally {
    $w.Quit()
}
