if (-not (Test-Path -Path "./data" -PathType Container)) {
    Write-Host "Creating 'data' directory..."
    New-Item -Path "./data" -ItemType Directory
}

$url = "https://www.kaggle.com/api/v1/datasets/download/natezhang123/social-anxiety-dataset"
$outputFile = "./social-anxiety-dataset.zip"
Write-Host "Downloading $url to $outputFile..."
Invoke-WebRequest -Uri $url -OutFile $outputFile

$destination = "./data"
Write-Host "Extracting $outputFile to $destination..."
Expand-Archive -Path $outputFile -DestinationPath $destination -Force

Write-Host "Removing $outputFile..."
Remove-Item -Path $outputFile